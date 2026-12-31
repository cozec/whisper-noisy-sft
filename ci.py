"""Paired bootstrap over speakers for the mean-WER difference of two models.

Usage: python ci.py logs/a.json logs/b.json  (files from evaluate.py --dump)
Several seeds: python ci.py a1.json a2.json --vs b1.json b2.json
"""

import json
import sys

import numpy as np
from jiwer import process_words

from common import NORMALIZE


def counts(path):
    """Return errors and reference words as arrays of shape (speaker, snr)."""
    with open(path) as f:
        rows = json.load(f)
    speakers = sorted({r[1] for r in rows})
    snrs = sorted({r[0] for r in rows})
    errors = np.zeros((len(speakers), len(snrs)))
    words = np.zeros_like(errors)
    for snr, speaker, ref, hyp in rows:
        out = process_words(NORMALIZE(ref), hyp)
        cell = speakers.index(speaker), snrs.index(snr)
        errors[cell] += out.substitutions + out.deletions + out.insertions
        words[cell] += out.hits + out.substitutions + out.deletions
    return errors, words


def mean_wer(errors, words, pick):
    """Mean over SNRs of the corpus WER for the picked speakers."""
    return (errors[pick].sum(0) / words[pick].sum(0)).mean()


def main():
    """Print WER(b) - WER(a) with a 95% interval."""
    args = sys.argv[1:]
    cut = args.index("--vs") if "--vs" in args else 1
    names_a, names_b = args[:cut], args[cut:]
    names_b = [x for x in names_b if x != "--vs"]
    runs_a = [counts(x) for x in names_a]
    runs_b = [counts(x) for x in names_b]
    everyone = np.arange(len(runs_a[0][0]))
    if len(runs_a) == len(runs_b) > 1:
        for x, y, run_a, run_b in zip(names_a, names_b, runs_a, runs_b):
            diff = mean_wer(*run_b, everyone) - mean_wer(*run_a, everyone)
            print(f"  {y} - {x}: {100 * diff:+.2f}")
    # Average errors over seeds; the reference words are the same.
    a = np.mean([r[0] for r in runs_a], axis=0), runs_a[0][1]
    b = np.mean([r[0] for r in runs_b], axis=0), runs_b[0][1]
    n = len(a[0])
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(10000):
        pick = rng.integers(0, n, n)
        diffs.append(mean_wer(*b, pick) - mean_wer(*a, pick))
    point = mean_wer(*b, np.arange(n)) - mean_wer(*a, np.arange(n))
    low, high = np.percentile(diffs, [2.5, 97.5])
    print(f"{"+".join(names_b)} - {"+".join(names_a)}: {100 * point:+.2f} points "
          f"(95% CI {100 * low:+.2f} to {100 * high:+.2f}, {n} speakers)")


if __name__ == "__main__":
    main()
