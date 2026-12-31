"""Run the second RL experiment: converge SFT, pilot, gate, seeds, test.

Finished stages are skipped, so the script can be restarted after a crash.
"""

import json
import re
import subprocess
import sys
import time
from pathlib import Path

LOGS, RUNS = Path("logs/v2"), Path("runs/v2")
NOTE = Path("logs/rl_v2_progress.md")
SFT = str(RUNS / "sft")
LRS = ("1e-6", "3e-6", "1e-5")
GATE = 0.001  # MWER must beat CE on dev by 0.1 WER points.
SEEDS = (0, 1, 2)


def note(text):
    """Append a line to the progress note and the console."""
    with open(NOTE, "a") as f:
        f.write(f"- {time.strftime('%m-%d %H:%M')} {text}\n")
    print(text, flush=True)


def run(cmd, log):
    """Run a script to a log, touching the note so no second run starts."""
    with open(log, "w") as f:
        proc = subprocess.Popen([sys.executable, *cmd], stdout=f,
                                stderr=subprocess.STDOUT)
        while proc.poll() is None:
            NOTE.touch()
            time.sleep(5)
    if proc.returncode:
        note(f"FAILED: {' '.join(cmd)}; see {log}")
        sys.exit(1)


def train(name, mode, *extra):
    """Train one model unless done; return (best dev WER, data checksum)."""
    log = LOGS / f"{name}.log"
    if not log.exists() or "done best_dev_wer" not in log.read_text():
        note(f"training {name}")
        run(["train.py", mode, "--out", str(RUNS / name), "--eval-limit",
             "500", "--decay", *extra], log)
    text = log.read_text()
    best = float(re.search(r"done best_dev_wer (\S+)", text)[1])
    note(f"{name}: best dev WER {100 * best:.2f}")
    return best, re.findall(r"data (\w{8})", text)[-1]


def arm(name, mode, lr, steps, seed=0, ce_weight="0.1"):
    """Train one comparison arm from the converged SFT model."""
    extra = [] if mode == "sft" else ["--ce-weight", ce_weight]
    if mode != "sft":
        extra += ["--samples", "8"]
    return train(name, mode, "--init", SFT, "--lr", lr, "--steps", str(steps),
                 "--batch-size", "4", "--snr-max", "5", "--seed", str(seed),
                 "--eval-every", str(min(250, steps // 3)), *extra)


def score(name, model, split):
    """Score a model on a test split unless done; return its dump path."""
    dump, log = LOGS / f"{name}_{split}.json", LOGS / f"{name}_{split}.log"
    if not log.exists() or '"wer"' not in log.read_text():
        note(f"scoring {name} on {split}")
        run(["evaluate.py", "--model", model, "--split", split, "--dump",
             str(dump)], log)
    wer = json.loads(log.read_text().strip().splitlines()[-1])["wer"]
    note(f"{name} {split}: WER {100 * wer['mean']:.2f}")
    return str(dump), wer["mean"]


def main():
    """Run every stage in order, stopping at the gate if RL shows no gain."""
    LOGS.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    _, wer = score("old_sft", "runs/sft", "test")
    if abs(wer - 0.15253) > 0.0002:
        note(f"STOPPED: old SFT scored {wer:.5f}, expected 0.15253")
        sys.exit(1)
    train("sft", "sft", "--init", "runs/ctrl_sft", "--lr", "1e-5", "--steps",
          "6000", "--eval-every", "500", "--patience", "3")

    ce = {lr: arm(f"pilot_ce_{lr}", "sft", lr, 600) for lr in LRS}
    mwer = {(lr, "0.1"): arm(f"pilot_mwer_{lr}", "mwer", lr, 600)
            for lr in LRS}
    best_ce = min(ce, key=ce.get)
    best_mwer = min(mwer, key=mwer.get)
    rl = arm(f"pilot_rl_{best_mwer[0]}", "rl", best_mwer[0], 600)
    if ce[best_ce][0] - mwer[best_mwer][0] < GATE:
        key = best_mwer[0], "0.01"
        mwer[key] = arm(f"pilot_mwer_{key[0]}_ce0.01", "mwer", key[0], 600,
                        ce_weight="0.01")
        best_mwer = min(mwer, key=mwer.get)
    crcs = {x[1] for x in [*ce.values(), *mwer.values(), rl]}
    if len(crcs) != 1:
        note(f"STOPPED: pilot arms saw different data: {crcs}")
        sys.exit(1)
    gain = ce[best_ce][0] - mwer[best_mwer][0]
    note(f"pilot: CE {best_ce}, MWER {best_mwer}, gain {100 * gain:.2f}")
    if gain < GATE:
        note("GATE FAILED: no MWER advantage on dev. Test sets not scored. "
             "Next: write up the negative result.")
        return

    for seed in SEEDS:
        a = arm(f"ce_s{seed}", "sft", best_ce, 1500, seed)
        b = arm(f"mwer_s{seed}", "mwer", best_mwer[0], 1500, seed,
                best_mwer[1])
        if a[1] != b[1]:
            note(f"STOPPED: seed {seed} arms saw different data")
            sys.exit(1)
    for split in ("test-other", "test"):
        score("sft", SFT, split)
        dumps = {m: [score(f"{m}_s{s}", str(RUNS / f"{m}_s{s}"), split)[0]
                     for s in SEEDS] for m in ("ce", "mwer")}
        run(["ci.py", *dumps["ce"], "--vs", *dumps["mwer"]],
            LOGS / f"ci_{split}.txt")
        note(f"CI {split}: " + (LOGS / f"ci_{split}.txt").read_text())
    note("ALL STAGES DONE. Next: write up the results.")


if __name__ == "__main__":
    main()
