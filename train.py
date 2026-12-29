"""Fine-tune Whisper on noisy speech: supervised (sft) or RL (rl).

RL is self-critical sequence training: sample transcripts, reward each by its
negative word error rate, and use the greedy transcript's reward as baseline.
"""

import argparse
import random
import time

import torch
from jiwer import wer

from common import (DEVICE, MODEL, NORMALIZE, features, load_model,
                    transcribe)
from data import noise_files, noisy, utterances
from evaluate import evaluate


# Transcripts are capped and padded to one length: every new tensor shape
# makes MPS build a new graph, which is slow and grows memory.
MAX_TOKENS = 128


def sft_loss(model, processor, feats, refs):
    """Cross-entropy against the reference transcripts."""
    enc = processor.tokenizer(refs, return_tensors="pt", padding=True)
    labels = enc.input_ids.masked_fill(enc.attention_mask == 0, -100)
    return model(input_features=feats, labels=labels.to(DEVICE)).loss, {}


def rl_loss(model, processor, feats, refs, samples, temperature, ce_weight):
    """REINFORCE with a greedy-decoding baseline, plus weighted cross-entropy.

    The cross-entropy term anchors the model to the transcripts; RL alone
    drifted into producing far too many words.
    """
    raw_refs, refs = refs, [NORMALIZE(r) for r in refs]
    _, greedy = transcribe(model, processor, feats, do_sample=False,
                           max_new_tokens=MAX_TOKENS)
    ids, texts = transcribe(model, processor, feats, do_sample=True,
                            temperature=temperature,
                            num_return_sequences=samples,
                            max_new_tokens=MAX_TOKENS)
    advantage = torch.tensor([
        wer(refs[i // samples], greedy[i // samples])
        - wer(refs[i // samples], text)
        for i, text in enumerate(texts)
    ], device=DEVICE).clamp(-1, 1)

    # Encode each clip once and share it across its samples to save memory.
    encoded = model.model.encoder(feats).last_hidden_state
    enc = processor.tokenizer(raw_refs, return_tensors="pt", padding=True)
    labels = enc.input_ids.masked_fill(enc.attention_mask == 0, -100)
    labels = torch.nn.functional.pad(
        labels, (0, MAX_TOKENS - labels.shape[1]), value=-100)
    ce = model(encoder_outputs=(encoded,), labels=labels.to(DEVICE)).loss
    encoded = encoded.repeat_interleave(samples, dim=0)
    start = model.generation_config.decoder_start_token_id
    if ids[0, 0] != start:
        ids = torch.cat([ids.new_full((len(ids), 1), start), ids], dim=1)
    eos = processor.tokenizer.eos_token_id
    ids = torch.nn.functional.pad(
        ids, (0, MAX_TOKENS + 1 - ids.shape[1]), value=eos)
    logits = model(encoder_outputs=(encoded,),
                   decoder_input_ids=ids[:, :-1]).logits
    target = ids[:, 1:]
    logp = logits.log_softmax(-1).gather(2, target[..., None])[..., 0]
    # Count tokens up to and including the first end-of-text.
    mask = (target == eos).cumsum(1) - (target == eos).long() == 0
    loss = -(advantage * (logp * mask).sum(1) / mask.sum(1)).mean()
    return loss + ce_weight * ce, {"ce": ce.item(), "adv": advantage.mean().item(),
                  "moved": (advantage != 0).float().mean().item()}


def main():
    """Train one stage and keep the checkpoint with the best dev WER."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("sft", "rl"))
    parser.add_argument("--init", default=MODEL, help="starting checkpoint")
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--ce-weight", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0, help="data order")
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--eval-limit", type=int, default=200)
    args = parser.parse_args()
    lr = args.lr or {"sft": 1e-5, "rl": 5e-7}[args.mode]

    batch_size = args.batch_size or {"sft": 8, "rl": 4}[args.mode]
    torch.manual_seed(0)
    rng = random.Random(args.seed)
    model, processor = load_model(args.init)
    items = utterances("train")
    noises = noise_files("train")
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    best = evaluate(model, processor, "dev", args.eval_limit)["mean"]
    model.save_pretrained(args.out)
    print(f"step 0 dev_wer {best:.4f}", flush=True)
    began = time.time()
    for step in range(1, args.steps + 1):
        batch = rng.sample(items, batch_size)
        audios = [noisy(p, noises, rng.uniform(-8, 15), rng)
                  for p, _ in batch]
        refs = [t for _, t in batch]
        feats = features(processor, audios)
        # The model stays in eval mode: dropout would make the RL
        # log-probabilities differ from the ones the samples came from.
        if args.mode == "sft":
            loss, info = sft_loss(model, processor, feats, refs)
        else:
            loss, info = rl_loss(model, processor, feats, refs,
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
            print(f"step {step} dev_wer {score:.4f}", flush=True)
            if score < best:
                best = score
                model.save_pretrained(args.out)


if __name__ == "__main__":
    main()
