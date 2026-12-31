"""LibriSpeech + ESC-50 loading and noise mixing."""

import csv
import random
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 16000
ROOT = Path(__file__).parent / "data"
SPLITS = {
    "train": ROOT / "LibriSpeech/train-clean-100",
    "dev": ROOT / "LibriSpeech/dev-clean",
    "test": ROOT / "LibriSpeech/test-clean",
    "test-other": ROOT / "LibriSpeech/test-other",
}


def utterances(split):
    """Return a sorted list of (flac_path, transcript) for a split."""
    items = []
    for trans in sorted(SPLITS[split].rglob("*.trans.txt")):
        for line in trans.read_text().splitlines():
            uid, text = line.split(" ", 1)
            items.append((trans.parent / f"{uid}.flac", text.lower()))
    if not items:
        raise FileNotFoundError(f"no transcripts under {SPLITS[split]}")
    return items


def noise_files(split):
    """Return ESC-50 files for a split, with disjoint noise classes.

    Of the 50 classes, 35 are used for training, 5 for dev and 10 for test,
    so evaluation noise types are never seen in training.
    """
    base = ROOT / "ESC-50-master"
    with open(base / "meta/esc50.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    classes = sorted({r["category"] for r in rows})
    random.Random(0).shuffle(classes)
    keep = set(
        {"test": classes[:10], "dev": classes[10:15], "train": classes[15:]}[
            split.removesuffix("-other")
        ]
    )
    return [base / "audio" / r["filename"] for r in rows
            if r["category"] in keep]


def load(path):
    """Read an audio file as 16 kHz mono float32."""
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SR:
        audio = resample_poly(audio, SR, sr).astype("float32")
    return audio


def mix(speech, noise, snr_db, rng):
    """Add noise to speech at the given SNR, looping the noise as needed."""
    reps = len(speech) // len(noise) + 2
    noise = np.tile(noise, reps)
    start = rng.randrange(len(noise) - len(speech))
    noise = noise[start:start + len(speech)]
    gain = np.sqrt(
        np.mean(speech**2) / (np.mean(noise**2) + 1e-10) / 10 ** (snr_db / 10)
    )
    out = speech + gain * noise
    return (out / max(1.0, np.abs(out).max())).astype("float32")


def noisy(path, noises, snr_db, rng):
    """Load one utterance and mix it with a random noise file."""
    return mix(load(path), load(rng.choice(noises)), snr_db, rng)
