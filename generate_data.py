"""
Generate guess training data by self-play in the simulator.

Usage:
    python generate_data.py --split train --games 100000
    python generate_data.py --split validation --games 20000

The bot plays with the exact solver; at each forced guess it takes the
solver's choice, or with probability --epsilon a random candidate
(ml.features.candidates). Every guess becomes one row: the chosen
cell's features, whether the click was safe, and whether the game was
eventually won.

Output: data/training/<split>_<level>.npz (+ .json with the settings).
Game i uses seed SPLIT_SEED + i (ml/seeds.py), and the exploration
randomness is seeded from the game seed, so the file is identical for
any number of workers.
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
from ml.features import FEATURE_NAMES, N_FEATURES
from ml.policies import ExplorePolicy
from ml.seeds import MAX_GAMES_PER_SPLIT, SPLITS


DATA = Path(__file__).resolve().parent / "data" / "training"


def play_one(job):
    level, game_seed, epsilon = job

    simulator = ClassicSimulator(seed=game_seed)
    simulator.set_level(level)
    policy = ExplorePolicy(epsilon, random.Random(f"explore-{game_seed}"))
    bot = ClassicBot(simulator, verbose=False, policy=policy)
    result = bot.play_game()

    n = len(policy.rows)
    x = (np.stack([row[0] for row in policy.rows]) if n
         else np.zeros((0, N_FEATURES), np.float32))
    safe = np.ones(n, np.int8)

    if result.lost_on_guess and n:
        safe[-1] = 0

    return {
        "x": x,
        "safe": safe,
        "won": np.full(n, result.won, np.int8),
        "explored": np.array([row[1] for row in policy.rows], np.int8),
        "decision": np.array([row[2] for row in policy.rows], np.int16),
        "game_seed": np.full(n, game_seed, np.int64),
        "game_won": result.won,
    }


def generate(level, split, games, epsilon, workers, out=None, verbose=True):
    if games > MAX_GAMES_PER_SPLIT:
        raise ValueError("too many games: splits would overlap")

    base = SPLITS[split]
    jobs = [(level, base + i, epsilon) for i in range(1, games + 1)]
    parts, wins = [], 0
    start = time.time()

    with Pool(workers) as pool:
        for i, part in enumerate(pool.imap(play_one, jobs, chunksize=16), 1):
            parts.append(part)
            wins += part["game_won"]

            if verbose and (i % max(1, games // 10) == 0 or i == games):
                rows = sum(len(p["safe"]) for p in parts)
                print(f"{i:7d} games | {rows:8d} rows | won {wins / i:.1%} | "
                      f"{i / (time.time() - start):.0f} games/s", flush=True)

    data = {
        key: np.concatenate([p[key] for p in parts])
        for key in ("x", "safe", "won", "explored", "decision", "game_seed")
    }

    out = Path(out) if out else DATA / f"{split}_{level}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, feature_names=np.array(FEATURE_NAMES), **data)

    summary = {
        "level": level, "split": split, "games": games, "epsilon": epsilon,
        "first_seed": base + 1, "rows": int(len(data["safe"])),
        "win_rate": wins / games,
        "safe_rows": int(data["safe"].sum()),
        "explored_rows": int(data["explored"].sum()),
    }
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2))

    if verbose:
        print(f"wrote {out}: {summary}")

    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", choices=tuple(LEVELS), default="expert")
    parser.add_argument("--split", choices=tuple(SPLITS), default="train")
    parser.add_argument("--games", type=int, default=100_000)
    parser.add_argument("--epsilon", type=float, default=0.25)
    parser.add_argument("--workers", type=int,
                        default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    with keep_awake():
        generate(args.level, args.split, args.games, args.epsilon,
                 args.workers, args.out)


if __name__ == "__main__":
    main()
