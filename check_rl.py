"""Checks of the RL losses to run before any long training job."""

import random
import sys
import time

import torch

from common import features, load_model, transcribe
from data import noise_files, noisy, utterances
from train import (MAX_TOKENS, expected_errors, mwer_loss, sample,
                   token_logp, word_errors)


def main():
    """Check the prompt, the tie case, and that MWER lowers word errors."""
    model, processor = load_model(sys.argv[1])
    torch.manual_seed(0)
    rng = random.Random(0)
    noises = noise_files("train")
    items = rng.sample(utterances("train"), 16)
    audios = [noisy(p, noises, 0, rng) for p, _ in items]
    refs = [t for _, t in items]
    agree = total = 0
    for i in range(0, 16, 4):
        feats = features(processor, audios[i:i + 4])
        ids, _ = transcribe(model, processor, feats, do_sample=False,
                            max_new_tokens=MAX_TOKENS)
        with torch.no_grad():
            encoded = model.model.encoder(feats).last_hidden_state
            logp, mask = token_logp(model, processor, encoded, ids)
        prompt = ids.new_tensor([50257, 50362]).expand(len(ids), -1)
        with torch.no_grad():
            top = model(encoder_outputs=(encoded,), decoder_input_ids=torch
                        .cat([prompt, ids[:, :-1]], 1)).logits[:, 1:]
        same = top.argmax(-1) == ids
        agree += (same & mask).sum().item()
        total += mask.sum().item()
        assert logp[:, 0].min() > -10, "first token looks impossible"
    print(f"greedy tokens reproduced: {agree / total:.4f}")
    assert agree / total >= 0.99

    feats, refs = features(processor, audios[:4]), refs[:4]
    ids, texts = sample(model, processor, feats, 8, 0.5)
    errors = word_errors(refs, texts)

    def fixed_set():
        """Expected errors of the current model on the fixed samples."""
        with torch.no_grad():
            encoded = model.model.encoder(feats).last_hidden_state
            logp, mask = token_logp(model, processor, encoded, ids)
        return expected_errors(logp, mask, ids, errors)[0].mean().item()

    encoded = model.model.encoder(feats).last_hidden_state
    logp, mask = token_logp(model, processor, encoded, ids)
    tied = torch.full_like(errors, 3)
    expected, mean = expected_errors(logp, mask, ids, tied)
    (expected - mean).mean().backward()
    grad = max(p.grad.abs().max().item() for p in model.parameters()
               if p.grad is not None)
    print(f"tied samples: loss {(expected - mean).mean().item():.1e}, "
          f"largest gradient {grad:.1e}")
    assert abs((expected - mean).mean().item()) < 1e-4 and grad < 1e-3
    del encoded, logp, mask, expected

    before = fixed_set()
    fresh_before = errors.mean().item()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-6)
    began = time.time()
    for _ in range(50):
        # No cross-entropy: any improvement comes from the reward.
        loss, _ = mwer_loss(model, processor, feats, refs, 8, 0.5, 0.0)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    print(f"sec/step {(time.time() - began) / 50:.2f}")
    after = fixed_set()
    _, texts = sample(model, processor, feats, 8, 0.5)
    fresh = word_errors(refs, texts).mean().item()
    print(f"expected errors, fixed samples: {before:.2f} -> {after:.2f}; "
          f"mean errors, fresh samples: {fresh_before:.2f} -> {fresh:.2f}")
    assert after < before and fresh < fresh_before
    print("all checks passed")


if __name__ == "__main__":
    main()
