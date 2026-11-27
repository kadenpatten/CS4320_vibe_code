"""
Reproduce the reported results from scratch: generate data, train the
guess model, and evaluate it against the solver, all in the simulator.

Usage:
    python reproduce.py            # full run
    python reproduce.py --quick    # small smoke test, a few minutes

The quick run writes to separate files (data/training/quick_*,
models/quick_*, results/quick_*), so it never overwrites the full ones.
"""

import argparse
import subprocess
import sys
from pathlib import Path

from game.classic import LEVELS
from keep_awake import keep_awake


ROOT = Path(__file__).resolve().parent

FULL = dict(train_games=100_000, validation_games=20_000, test_games=20_000,
            prefix="")
QUICK = dict(train_games=3_000, validation_games=1_000, test_games=1_000,
             prefix="quick_")


def step(*args):
    command = [sys.executable, "-u", *map(str, args)]
    print("\n$ " + " ".join(command[1:]), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    with keep_awake():
        pipeline(args)


def pipeline(args):
    cfg = QUICK if args.quick else FULL
    data = ROOT / "data" / "training"
    model = ROOT / "models" / f"{cfg['prefix']}guess_model"
    workers = ["--workers", args.workers] if args.workers else []
    files = {"train": [], "validation": []}

    for level in LEVELS:
        for split in ("train", "validation"):
            out = data / f"{cfg['prefix']}{split}_{level}.npz"
            files[split].append(out)
            step("generate_data.py", "--level", level, "--split", split,
                 "--games", cfg[f"{split}_games"], "--out", out, *workers)

    step("train.py", "--train", *files["train"],
         "--validation", *files["validation"], "--out", model)
    step("evaluate.py", "--model", model.with_suffix(".joblib"),
         "--games", cfg["test_games"],
         "--out", ROOT / "results" / f"{cfg['prefix']}evaluation", *workers)


if __name__ == "__main__":
    main()
