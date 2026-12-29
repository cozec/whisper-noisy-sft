"""Model loading, transcription and WER shared by training and evaluation."""

import torch
from jiwer import wer
from transformers import (WhisperForConditionalGeneration, WhisperProcessor,
                          logging)
from whisper_normalizer.english import EnglishTextNormalizer

from data import SR

logging.set_verbosity_error()

MODEL = "openai/whisper-base.en"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
NORMALIZE = EnglishTextNormalizer()


def load_model(path=MODEL):
    """Return (model, processor) on the accelerator, in eval mode."""
    processor = WhisperProcessor.from_pretrained(MODEL)
    model = WhisperForConditionalGeneration.from_pretrained(path).to(DEVICE)
    return model.eval(), processor


def features(processor, audios):
    """Turn a list of waveforms into a batch of log-mel features."""
    return processor(
        audios, sampling_rate=SR, return_tensors="pt"
    ).input_features.to(DEVICE)


@torch.no_grad()
def transcribe(model, processor, feats, **kwargs):
    """Generate token ids and their decoded, normalized text."""
    kwargs.setdefault("max_new_tokens", 200)
    ids = model.generate(feats, **kwargs)
    texts = processor.batch_decode(ids, skip_special_tokens=True)
    return ids, [NORMALIZE(t) for t in texts]


def error_rate(refs, hyps):
    """Corpus WER between raw references and normalized hypotheses."""
    return wer([NORMALIZE(r) for r in refs], hyps)
