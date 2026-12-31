"""Fine-tune Whisper on noisy speech: sft, rl or mwer.

sft: cross-entropy on the reference transcripts.
rl: self-critical sequence training. Sample transcripts, reward each by its
negative word error rate, and use the greedy transcript's reward as baseline.
mwer: minimize the expected number of word errors over sampled transcripts.
"""

import argparse
import random
import time
import zlib

import torch
from jiwer import process_words, wer

from common import (DEVICE, MODEL, NORMALIZE, features, load_model,
                    transcribe)
from data import noise_files, noisy, utterances
from evaluate import evaluate


# Transcripts are capped and padded to one length: every new tensor shape
# makes MPS build a new graph, which is slow and grows memory.
MAX_TOKENS = 128


def reference_labels(processor, refs):
    """Return label ids, without the start token the model adds itself."""
    enc = processor.tokenizer(refs, return_tensors="pt", padding=True)
    return enc.input_ids.masked_fill(enc.attention_mask == 0, -100)[:, 1:]


def sft_loss(model, processor, feats, refs):
    """Cross-entropy against the reference transcripts."""
    labels = reference_labels(processor, refs)
    return model(input_features=feats, labels=labels.to(DEVICE)).loss, {}


def sample(model, processor, feats, samples, temperature):
    """Sample transcripts; return padded token ids and normalized text."""
    ids, texts = transcribe(model, processor, feats, do_sample=True,
                            temperature=temperature,
                            num_return_sequences=samples,
                            max_new_tokens=MAX_TOKENS)
    eos = processor.tokenizer.eos_token_id
    ids = torch.nn.functional.pad(
        ids, (0, MAX_TOKENS - ids.shape[1]), value=eos)
    return ids, texts


def encode_with_ce(model, processor, feats, refs):
    """Return encoder states and the cross-entropy on the references."""
    encoded = model.model.encoder(feats).last_hidden_state
    labels = reference_labels(processor, refs)
    labels = torch.nn.functional.pad(
        labels, (0, MAX_TOKENS - labels.shape[1]), value=-100)
    ce = model(encoder_outputs=(encoded,), labels=labels.to(DEVICE)).loss
    return encoded, ce


def token_logp(model, processor, encoded, ids):
    """Return log-probabilities of generated tokens and their mask.

    generate() strips the prompt, so all of it must be put back: scoring
    without <|notimestamps|> makes the first word look nearly impossible.
    """
    tok = processor.tokenizer
    prompt = ids.new_tensor([
        model.generation_config.decoder_start_token_id,
        tok.convert_tokens_to_ids("<|notimestamps|>")])
    # Encode each clip once and share it across its samples to save memory.
    encoded = encoded.repeat_interleave(len(ids) // len(encoded), dim=0)
    inputs = torch.cat([prompt.expand(len(ids), -1), ids[:, :-1]], dim=1)
    logits = model(encoder_outputs=(encoded,),
                   decoder_input_ids=inputs).logits[:, len(prompt) - 1:]
    logp = -torch.nn.functional.cross_entropy(
        logits.transpose(1, 2), ids, reduction="none")
    # Keep tokens up to and including the first end-of-text.
    ended = ids == tok.eos_token_id
    return logp, ended.cumsum(1) - ended.long() == 0


def rl_loss(model, processor, feats, refs, samples, temperature, ce_weight):
    """REINFORCE with a greedy-decoding baseline, plus weighted cross-entropy.

    The cross-entropy term anchors the model to the transcripts; RL alone
    drifted into producing far too many words.
    """
    _, greedy = transcribe(model, processor, feats, do_sample=False,
                           max_new_tokens=MAX_TOKENS)
    ids, texts = sample(model, processor, feats, samples, temperature)
    norm = [NORMALIZE(r) for r in refs]
    advantage = torch.tensor([
        wer(norm[i // samples], greedy[i // samples])
        - wer(norm[i // samples], text)
        for i, text in enumerate(texts)
    ], device=DEVICE).clamp(-1, 1)
    encoded, ce = encode_with_ce(model, processor, feats, refs)
    logp, mask = token_logp(model, processor, encoded, ids)
    loss = -(advantage * (logp * mask).sum(1) / mask.sum(1)).mean()
    return loss + ce_weight * ce, {
        "ce": ce.item(), "adv": advantage.mean().item(),
        "moved": (advantage != 0).float().mean().item()}


def word_errors(refs, texts):
    """Return word error counts, shape (clip, sample)."""
    per_clip = len(texts) // len(refs)
    outs = [process_words(NORMALIZE(refs[i // per_clip]), t)
            for i, t in enumerate(texts)]
    return torch.tensor([
        float(o.substitutions + o.deletions + o.insertions) for o in outs
    ], device=DEVICE).view(len(refs), per_clip)


def expected_errors(logp, mask, ids, errors):
    """Return expected and mean word errors over each clip's unique samples."""
    clips, per_clip = errors.shape
    rows = ids.view(clips, per_clip, -1).tolist()
    unique = torch.tensor([
        [row not in clip[:j] for j, row in enumerate(clip)] for clip in rows
    ], device=ids.device)
    total = (logp * mask).sum(1).view(clips, per_clip)
    weight = total.masked_fill(~unique, float("-inf")).softmax(1)
    mean = (errors * unique).sum(1) / unique.sum(1)
    return (weight * errors).sum(1), mean


def mwer_loss(model, processor, feats, refs, samples, temperature,
              ce_weight):
    """Minimum word error rate training, plus weighted cross-entropy.

    The loss is the expected number of word errors under the model's
    probabilities, renormalized over the samples of each clip.
    """
    ids, texts = sample(model, processor, feats, samples, temperature)
    errors = word_errors(refs, texts)
    encoded, ce = encode_with_ce(model, processor, feats, refs)
    logp, mask = token_logp(model, processor, encoded, ids)
    expected, mean = expected_errors(logp, mask, ids, errors)
    # Subtracting the mean leaves the gradient unchanged.
    loss = (expected - mean).mean()
    return loss + ce_weight * ce, {
        "ce": ce.item(), "errors": mean.mean().item(),
        "spread": (errors.amax(1) > errors.amin(1)).float().mean().item()}


def main():
    """Train one stage and keep the checkpoint with the best dev WER."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("sft", "rl", "mwer"))
    parser.add_argument("--init", default=MODEL, help="starting checkpoint")
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--ce-weight", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0, help="data order and sampling")
    parser.add_argument("--snr-max", type=float, default=15)
    parser.add_argument("--decay", action="store_true",
                        help="decay the learning rate linearly to zero")
    parser.add_argument("--patience", type=int, default=None,
                        help="stop after this many evaluations in a row "
                             "without a 0.1-point gain")
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--eval-limit", type=int, default=200)
    args = parser.parse_args()
    lr = args.lr or {"sft": 1e-5, "rl": 5e-7, "mwer": 1e-6}[args.mode]

    batch_size = args.batch_size or {"sft": 8, "rl": 4, "mwer": 4}[args.mode]
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    model, processor = load_model(args.init)
    items = utterances("train")
    noises = noise_files("train")
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    best = evaluate(model, processor, "dev", args.eval_limit)["mean"]
    model.save_pretrained(args.out)
    print(f"step 0 dev_wer {best:.4f}", flush=True)
    began = time.time()
    target, stale, data_crc = best, 0, 0
    for step in range(1, args.steps + 1):
        if args.decay:
            opt.param_groups[0]["lr"] = lr * (1 - (step - 1) / args.steps)
        batch = rng.sample(items, batch_size)
        audios = [noisy(p, noises, rng.uniform(-8, args.snr_max), rng)
                  for p, _ in batch]
        refs = [t for _, t in batch]
        for audio in audios:
            data_crc = zlib.crc32(audio.tobytes(), data_crc)
        feats = features(processor, audios)
        # The model stays in eval mode: dropout would make the RL
        # log-probabilities differ from the ones the samples came from.
        if args.mode == "sft":
            loss, info = sft_loss(model, processor, feats, refs)
        else:
            loss_fn = {"rl": rl_loss, "mwer": mwer_loss}[args.mode]
            loss, info = loss_fn(model, processor, feats, refs,
                                 args.samples, args.temperature,
                                 args.ce_weight)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if DEVICE == "mps":
            torch.mps.empty_cache()
        if step % 20 == 0:
            extra = " ".join(f"{k} {v:.4f}" for k, v in info.items())
            print(f"step {step} loss {loss.item():.4f} {extra} "
                  f"sec/step {(time.time() - began) / step:.2f}", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            score = evaluate(model, processor, "dev", args.eval_limit)["mean"]
            print(f"step {step} dev_wer {score:.4f} data {data_crc:08x}",
                  flush=True)
            if score < best:
                best = score
                model.save_pretrained(args.out)
            stale += 1
            if score < target - 0.001:
                target, stale = score, 0
            if stale == args.patience:
                break
    print(f"done best_dev_wer {best:.5f}", flush=True)


if __name__ == "__main__":
    main()
