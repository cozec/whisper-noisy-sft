# RL fine-tuning of Whisper for noisy speech

`openai/whisper-base.en`, supervised fine-tuning (SFT) with cross-entropy (CE), then training that
targets word errors directly. **Minimum word error rate (MWER) training lowered WER by 0.68 points
on test-other and 0.54 on test-clean compared with a CE control on the same batches, in all three
seeds.** An earlier self-critical RL experiment had a bug and is kept below for the record.

Data: train on LibriSpeech train-clean-100, select checkpoints on dev-clean utterances,
test on all of test-other and test-clean. Noise is ESC-50 with disjoint classes for train, dev and test.

## MWER training

For each clip, sample 8 transcripts at temperature 0.5 and drop duplicates. The loss is the
expected number of word errors over them, plus a small cross-entropy term:

    loss = sum_i p_i * (errors_i - mean_errors) + 0.1 * CE

`p_i` is the model's probability of transcript `i`, renormalized over the samples.

1. **Converge SFT first**, so that extra training steps are not an easy gain: up to 6000 more steps
   with the learning rate decaying from 1e-5. Best dev WER was at step 4500.
2. **Pilot on dev:** three learning rates for each method, 600 steps. Go on only if MWER wins by at
   least 0.1 points (it won by 0.13).
3. **Final:** 1500 steps, batch 4, SNR -8 to 5 dB, three seeds per method. For each seed both
   methods get identical audio, confirmed by checksum. Checkpoints are chosen on 500 dev clips.
4. **Test once.** The success criterion was fixed before training: on test-other, a 95% interval
   below zero and a gain in all three seeds. Both were met.

### Results (WER %, average of three seeds)

| test-other (new, harder) | -5 dB | 0 dB | 5 dB | 10 dB | Mean |
|---|---|---|---|---|---|
| Converged SFT | 46.6 | 29.5 | 19.3 | 14.3 | 27.4 |
| + CE control | 45.9 | 29.5 | 19.2 | 14.3 | 27.2 |
| + MWER | 44.0 | 28.8 | 19.2 | 14.2 | 26.5 |

| test-clean | -5 dB | 0 dB | 5 dB | 10 dB | Mean |
|---|---|---|---|---|---|
| Converged SFT | 28.9 | 14.2 | 7.9 | 6.1 | 14.3 |
| + CE control | 28.8 | 14.3 | 7.9 | 5.9 | 14.3 |
| + MWER | 27.1 | 14.0 | 7.9 | 5.7 | 13.7 |

MWER minus CE, mean WER in points:

| Test set | Seed 0 | Seed 1 | Seed 2 | Average | 95% CI |
|---|---|---|---|---|---|
| test-other | -0.42 | -0.82 | -0.79 | **-0.68** | -1.07 to -0.33 |
| test-clean | -0.52 | -0.68 | -0.43 | **-0.54** | -0.85 to -0.30 |

Intervals are from a paired bootstrap over speakers (33 in test-other, 40 in test-clean).

### Limits

- The gain is small, and 70 to 80% of it is at -5 dB. At 5 dB there is almost none.
- The CE control did not improve on its starting model in seeds 1 and 2, so checkpoint selection
  kept the starting model. There the comparison is MWER against no further training.
- Batches and step counts match, compute does not: an MWER step takes about 4 times as long.
- Each method uses its own best learning rate from the dev pilot (CE 3e-6, MWER 1e-6).
- The interval resamples test speakers, with errors averaged over three seeds. Training variation
  is shown only by the per-seed differences.
- test-clean had been scored in earlier experiments; test-other had not.

### Reproduce

Needs test-other as well: https://www.openslr.org/resources/12/test-other.tar.gz. `run_v2.py`
starts from the `runs/sft` and `runs/ctrl_sft` checkpoints (see Run). It first checks that `runs/sft`
scores 15.25% on test-clean; remove that check if you retrain, because the label fix described below
changes the score slightly. All stages took about 19 hours on an Apple M5.

    python check_rl.py runs/ctrl_sft    # checks the losses first
    python run_v2.py

## First experiment: self-critical RL (superseded)

> **Correction:** these RL runs scored sampled transcripts without Whisper's `<|notimestamps|>`
> prompt token, so they do not show whether the reward helps. The bug is now fixed in `train.py`,
> along with a duplicated start token in the CE labels, so the commands below will not reproduce
> these numbers exactly. The base, SFT and control scores are valid for the models as trained.

### Test WER (%)

| Model | -5 dB | 0 dB | 5 dB | 10 dB | Mean |
|---|---|---|---|---|---|
| Base | 36.3 | 16.7 | 8.9 | 5.9 | 16.9 |
| SFT | 31.7 | 15.0 | 8.4 | 5.8 | 15.3 |
| SFT + RL | 30.1 | 14.9 | 8.2 | 5.6 | 14.7 |
| SFT + more SFT (matched control) | 30.2 | 14.9 | 8.2 | 5.7 | 14.7 |
| SFT + more SFT (lr 1e-5) | 29.9 | 14.8 | 8.3 | 5.8 | 14.7 |

SFT + RL minus SFT, mean WER: -0.56 points (95% CI -0.92 to -0.20, paired bootstrap over
the 40 test speakers).

**Extra training explains this gain, not the (wrongly scored) reward.** Both controls continue from the SFT checkpoint
for 2000 steps without the reward. The matched one uses the RL run's batches, batch size and
learning rate. SFT + RL minus the matched control: -0.04 points (95% CI -0.13 to +0.03).
Minus the lr 1e-5 control: -0.02 points (95% CI -0.36 to +0.36). The improvement over SFT
came from training longer.

## SFT in detail

### 1. Data preparation

Download into `data/`:

    mkdir -p data && cd data
    for f in train-clean-100 dev-clean test-clean; do
        curl -LO https://www.openslr.org/resources/12/$f.tar.gz && tar xzf $f.tar.gz
    done
    curl -L -o esc50.zip https://github.com/karolpiczak/ESC-50/archive/master.zip
    unzip -q esc50.zip

| Split | Speech | Utterances | Noise classes (of 50) | SNR |
|---|---|---|---|---|
| Train | train-clean-100 (251 speakers) | 28,539 | 35 | uniform, -8 to 15 dB |
| Dev | dev-clean | 200 of 2,703 | 5 | -5, 0, 5, 10 dB |
| Test | test-clean (40 speakers) | 2,620 | 10 | -5, 0, 5, 10 dB |

There is no offline preprocessing: noisy audio is mixed on the fly (`data.py`).

1. The 50 ESC-50 classes are shuffled with a fixed seed and divided between the splits, so dev
   and test noise types are never heard in training.
2. Speech and noise are read as 16 kHz mono (ESC-50 is resampled from 44.1 kHz).
3. A random noise file is looped to cover the utterance and cut at a random offset.
4. The noise is scaled so that `10 * log10(speech_power / noise_power)` equals the chosen SNR.
5. The mix is scaled down only if its peak would exceed 1.
6. Transcripts are lower-cased.

### 2. Model setup

- `openai/whisper-base.en` with its processor, loaded through Hugging Face `transformers`.
- Input: the processor turns each waveform into 80-bin log-mel features, padded to 30 s.
- All encoder and decoder weights are trainable: no LoRA, no frozen layers.
- The model stays in eval mode, so dropout is off.
- Device: MPS if available, otherwise CPU.

### 3. Fine-tuning

| Setting | Value |
|---|---|
| Loss | Token cross-entropy with teacher forcing; padding ignored |
| Optimizer | AdamW (PyTorch default weight decay) |
| Learning rate | 1e-5, constant |
| Batch size | 8 |
| Steps | 2000 (16,000 draws, less than one pass over the training set) |
| Gradient clipping | norm 1.0 |
| Checkpoint | best dev WER, checked every 250 steps |

Each step draws 8 utterances at random, mixes in noise, computes the features and tokenized
transcripts, and takes one optimizer step. Cross-entropy is not WER: it is a differentiable
stand-in, and WER is used only to choose the checkpoint and report results.

    python train.py sft --out runs/sft

It takes about 1.5 s per step on an Apple M5, roughly 50 minutes in total.

### 4. Training progress

| Step | 0 | 250 | 500 | 750 | 1000 | **1250** | 1500 | 1750 | 2000 |
|---|---|---|---|---|---|---|---|---|---|
| Dev WER (%) | 11.45 | 9.71 | 9.78 | 9.61 | 10.28 | **9.41** | 9.43 | 9.46 | 10.59 |

Most of the gain comes in the first 250 steps. The curve is bumpy, so keeping the best
checkpoint matters. The run had not converged: 2000 more steps lowered mean test WER from
15.3% to 14.7% (see the controls above).

### 5. Evaluation

    python evaluate.py --model runs/sft --dump logs/sft.json

Decoding is greedy. References and hypotheses go through Whisper's English text normalizer
before WER is computed. Seeds are fixed, so every model hears the same noisy audio.

## RL stability (first experiment)

The first RL run (reward only, lr 1e-6) diverged after step 250: dev WER reached 231%, with far
more words produced than spoken. Adding cross-entropy (weight 0.5) and lowering lr to 5e-7 kept
dev WER between 9.0% and 9.2%. The RL row is this second run, checkpoint chosen on dev. Both runs
had the prompt bug, which may have contributed to the divergence (not tested).

## Caveats (first experiment)

- One training seed. The interval covers test-speaker sampling, not training variance.
- The fix was made after the first run had been scored on test.

## Setup

    python3.12 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

See data preparation above. Developed on an Apple M5 (PyTorch MPS).

## Run

    python train.py sft --out runs/sft
    python train.py rl --init runs/sft --out runs/rl2
    python evaluate.py --model runs/sft --dump logs/sft.json
    python evaluate.py --model runs/rl2 --dump logs/rl2.json
    python ci.py logs/sft.json logs/rl2.json

Controls:

    python train.py sft --init runs/sft --out runs/ctrl_matched --batch-size 4 --lr 5e-7
    python train.py sft --init runs/sft --out runs/ctrl_sft --seed 1
