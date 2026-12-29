"""Paired bootstrap over speakers for the mean-WER difference of two models.

Usage: python ci.py logs/a.json logs/b.json  (files from evaluate.py --dump)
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
    a, b = counts(sys.argv[1]), counts(sys.argv[2])
    n = len(a[0])
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(10000):
        pick = rng.integers(0, n, n)
        diffs.append(mean_wer(*b, pick) - mean_wer(*a, pick))
    point = mean_wer(*b, np.arange(n)) - mean_wer(*a, np.arange(n))
    low, high = np.percentile(diffs, [2.5, 97.5])
    print(f"{sys.argv[2]} - {sys.argv[1]}: {100 * point:+.2f} points "
          f"(95% CI {100 * low:+.2f} to {100 * high:+.2f}, {n} speakers)")


if __name__ == "__main__":
    main()
