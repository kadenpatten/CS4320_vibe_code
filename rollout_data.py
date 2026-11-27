"""
Record decisions with rollout values for every top candidate.

Usage:
    python rollout_data.py --level expert --split validation --games 400
    python rollout_data.py --report data/training/rollouts_validation_expert.npz

The bot plays as the solver. At every forced guess, each of the top
--top-k candidates is revealed on --samples sampled mine layouts and
played out with the solver (ml.policies.RolloutRecorder). One row per
candidate: its features, its rollout outcomes, and whether it was the
solver's choice.

Used two ways:
* --report estimates the headroom: how much the win rate could rise by
  choosing guesses by rollout value instead of lowest P(mine).
* The per-candidate values are training labels (mean of the outcomes),
  far less noisy than the final result of a single game.

Game i uses seed SPLIT_SEED + i; rollout randomness is seeded from the
game seed, so the output doesn't depend on the number of workers.
"""

import argparse
import json
import os
import random
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from game.classic import LEVELS
from game.classic_bot import ClassicBot
from game.simulator import ClassicSimulator
from keep_awake import keep_awake
from ml.features import FEATURE_NAMES
from ml.policies import RolloutRecorder
from ml.rollouts import headroom
from ml.seeds import SPLITS


DATA = Path(__file__).resolve().parent / "data" / "training"


def play_one(job):
    level, game_seed, samples, top_k = job

    simulator = ClassicSimulator(seed=game_seed)
    simulator.set_level(level)
    recorder = RolloutRecorder(samples, top_k,
                               random.Random(f"rollout-{game_seed}"))
    bot = ClassicBot(simulator, verbose=False, policy=recorder)
    result = bot.play_game()

    return game_seed, result.won, result.guesses, recorder.decisions


def generate(level, split, games, samples, top_k, workers, out):
    base = SPLITS[split]
    jobs = [(level, base + i, samples, top_k) for i in range(1, games + 1)]
    rows = {k: [] for k in ("x", "outcomes", "is_solver", "first_click",
                            "decision", "rank", "game_seed")}
    decision_id = wins = guesses = 0
    start = time.time()

    with Pool(workers) as pool:
        for i, (seed, won, n_guesses, decisions) in enumerate(
            pool.imap(play_one, jobs), start=1
        ):
            wins += won
            guesses += n_guesses

            for d in decisions:
                k = len(d["x"])
                rows["x"].append(d["x"])
                rows["outcomes"].append(d["outcomes"].T)   # (k, samples)
                is_solver = np.zeros(k, np.int8)
                is_solver[d["solver_index"]] = 1
                rows["is_solver"].append(is_solver)
                rows["first_click"].append(np.full(k, d["first_click"], np.int8))
                rows["decision"].append(np.full(k, decision_id, np.int32))
                rows["rank"].append(np.arange(k, dtype=np.int8))
                rows["game_seed"].append(np.full(k, seed, np.int64))
                decision_id += 1

            if i % max(1, games // 20) == 0 or i == games:
                elapsed = time.time() - start
                print(f"{i:6d} games | {decision_id:6d} decisions | "
                      f"{i / elapsed * 3600:.0f} games/hour", flush=True)

    data = {k: np.concatenate(v) for k, v in rows.items()}
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, feature_names=np.array(FEATURE_NAMES), **data)

    summary = {
        "level": level, "split": split, "games": games, "samples": samples,
        "top_k": top_k, "first_seed": base + 1, "decisions": decision_id,
        "rows": int(len(data["decision"])), "solver_win_rate": wins / games,
        "guesses_per_game": guesses / games,
    }
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(f"wrote {out}: {summary}")

    return out


def report(path):
    """Headroom over all decisions, and over later guesses only."""

    path = Path(path)
    data = {k: v for k, v in np.load(path).items() if k != "feature_names"}
    summary = json.loads(path.with_suffix(".json").read_text())
    later = data["first_click"] == 0
    first_clicks = int((~later)[data["is_solver"] == 1].sum())

    results = {
        "all_guesses": headroom(data, summary["guesses_per_game"]),
        "later_guesses_only": headroom(
            {k: v[later] for k, v in data.items()},
            summary["guesses_per_game"] - first_clicks / summary["games"],
        ),
    }
    print(json.dumps(results, indent=2))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", choices=tuple(LEVELS), default="expert")
    parser.add_argument("--split", choices=tuple(SPLITS), default="validation")
    parser.add_argument("--games", type=int, default=400)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--workers", type=int,
                        default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--out", default=None)
    parser.add_argument("--report", default=None,
                        help="analyze an existing rollout file instead")
    args = parser.parse_args()

    if args.report:
        report(args.report)
        return

    out = Path(args.out) if args.out else (
        DATA / f"rollouts_{args.split}_{args.level}.npz")

    with keep_awake():
        generate(args.level, args.split, args.games, args.samples,
                 args.top_k, args.workers, out)


if __name__ == "__main__":
    main()
