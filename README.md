# RL fine-tuning of Whisper for noisy speech

`openai/whisper-base.en`, supervised fine-tuning (SFT), then self-critical sequence training
(reward = negative word error rate of sampled transcripts, greedy transcript as baseline).

Data: train on LibriSpeech train-clean-100, select checkpoints on 200 dev-clean utterances,
test on all of test-clean. Noise is ESC-50 with disjoint classes for train, dev and test.

## Test WER (%)

| Model | -5 dB | 0 dB | 5 dB | 10 dB | Mean |
|---|---|---|---|---|---|
| Base | 36.3 | 16.7 | 8.9 | 5.9 | 16.9 |
| SFT | 31.7 | 15.0 | 8.4 | 5.8 | 15.3 |
| SFT + RL | 30.1 | 14.9 | 8.2 | 5.6 | 14.7 |
| SFT + more SFT (matched control) | 30.2 | 14.9 | 8.2 | 5.7 | 14.7 |
| SFT + more SFT (lr 1e-5) | 29.9 | 14.8 | 8.3 | 5.8 | 14.7 |

SFT + RL minus SFT, mean WER: -0.56 points (95% CI -0.92 to -0.20, paired bootstrap over
the 40 test speakers).

**The RL reward does not explain this gain.** Both controls continue from the SFT checkpoint
for 2000 steps without the reward. The matched one uses the RL run's batches, batch size and
learning rate. SFT + RL minus the matched control: -0.04 points (95% CI -0.13 to +0.03).
Minus the lr 1e-5 control: -0.02 points (95% CI -0.36 to +0.36). The improvement over SFT
comes from training longer.

## RL stability

The first RL run (reward only, lr 1e-6) diverged after step 250: dev WER reached 231%, with far
more words produced than spoken. Adding cross-entropy (weight 0.5) and lowering lr to 5e-7 kept
dev WER between 9.0% and 9.2%. The RL row is this second run, checkpoint chosen on dev.

## Caveats

- One training seed. The interval covers test-speaker sampling, not training variance.
- The fix was made after the first run had been scored on test.

## Setup

    python3.12 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

Put the data under `data/`:

- [LibriSpeech](https://www.openslr.org/12): `data/LibriSpeech/{train-clean-100,dev-clean,test-clean}`
- [ESC-50](https://github.com/karolpiczak/ESC-50): `data/ESC-50-master`

Developed on an Apple M5 (PyTorch MPS).

## Run

    python train.py sft --out runs/sft
    python train.py rl --init runs/sft --out runs/rl2
    python evaluate.py --model runs/sft --dump logs/sft.json
    python evaluate.py --model runs/rl2 --dump logs/rl2.json
    python ci.py logs/sft.json logs/rl2.json

Controls:

    python train.py sft --init runs/sft --out runs/ctrl_matched --batch-size 4 --lr 5e-7
    python train.py sft --init runs/sft --out runs/ctrl_sft --seed 1
