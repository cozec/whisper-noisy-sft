"""WER by SNR on noisy speech, with a fixed seed so models are comparable."""

import argparse
import json
import random

from common import MODEL, error_rate, features, load_model, transcribe
from data import noise_files, noisy, utterances

SNRS = (-5, 0, 5, 10)


def evaluate(model, processor, split, limit, batch_size=16, dump=None):
    """Return {snr: WER} and the mean over SNRs.

    If dump is a list, append (snr, speaker, reference, hypothesis) rows.
    """
    items = utterances(split)
    random.Random(1).shuffle(items)
    items = items[:limit]
    noises = noise_files(split)
    result = {}
    for snr in SNRS:
        rng = random.Random(2)
        refs, hyps = [], []
        for i in range(0, len(items), batch_size):
            batch = items[i:i + batch_size]
            audios = [noisy(p, noises, snr, rng) for p, _ in batch]
            _, texts = transcribe(model, processor,
                                  features(processor, audios))
            refs += [t for _, t in batch]
            hyps += texts
        result[snr] = error_rate(refs, hyps)
        if dump is not None:
            dump += [(snr, p.stem.split("-")[0], r, h)
                     for (p, _), r, h in zip(items, refs, hyps)]
    result["mean"] = sum(result[s] for s in SNRS) / len(SNRS)
    return result


def main():
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--split", default="test",
                        choices=("dev", "test", "test-other"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dump", help="write per-utterance results here")
    args = parser.parse_args()
    model, processor = load_model(args.model)
    rows = []
    result = evaluate(model, processor, args.split, args.limit, dump=rows)
    if args.dump:
        with open(args.dump, "w") as f:
            json.dump(rows, f)
    print(json.dumps({"model": args.model, "split": args.split,
                      "wer": result}))


if __name__ == "__main__":
    main()
