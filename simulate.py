"""
Play many classic games offline in the simulator.

Usage:
    python simulate.py --level expert --games 10000 --workers 8
    python simulate.py --level beginner --games 1000 --seed 7
    python simulate.py --policy model --model models/guess_model.joblib

Writes runs/<timestamp>_sim_<level>/ with the same files as play.py
(config.json, games.jsonl, guesses.jsonl). Game i uses seed seed + i, so a
run is reproducible regardless of the number of workers.
"""

import argparse
import io
import json
import math
import os
import time
from multiprocessing import Pool
from pathlib import Path

from game.classic import LEVELS
from game.classic_bot import SOLVERS, ClassicBot, result_json
from game.simulator import ClassicSimulator
from keep_awake import keep_awake


RUNS = Path(__file__).resolve().parent / "runs"
POLICIES = ("solver", "model", "rollout")

_models = {}   # per worker process: model path -> loaded model


def wilson_interval(wins, games, z=1.96):
    """95% confidence interval for a win rate."""

    if games == 0:
        return 0.0, 1.0

    p = wins / games
    center = (p + z * z / (2 * games)) / (1 + z * z / games)
    half = (z / (1 + z * z / games)) * math.sqrt(
        p * (1 - p) / games + z * z / (4 * games * games)
    )

    return center - half, center + half


def make_policy(policy, model_path, game_seed=0, rollout=(10, 5)):
    if policy == "solver":
        return None

    if policy == "rollout":
        import random
        from ml.policies import RolloutPolicy

        samples, top_k = rollout
        return RolloutPolicy(samples, top_k,
                             random.Random(f"rollout-{game_seed}"))

    from ml.model_io import load_model
    from ml.policies import ModelPolicy

    if model_path not in _models:
        _models[model_path] = load_model(model_path)

    return ModelPolicy(_models[model_path])


def play_one(job):
    """Play game `index` with its own seed. Runs in a worker process."""

    level, seed, index, solver, policy, model_path, rollout = job
    simulator = ClassicSimulator(seed=seed + index)
    simulator.set_level(level)

    guesses = io.StringIO()
    bot = ClassicBot(simulator, verbose=False, guess_log=guesses,
                     solver=solver,
                     policy=make_policy(policy, model_path, seed + index,
                                        rollout))
    bot.game_index = index - 1   # play_game increments it to `index`.
    result = bot.play_game()

    return result_json(result), guesses.getvalue()


def run(level="expert", games=1000, seed=0, solver="exact", policy="solver",
        model=None, workers=None, name=None, verbose=True, samples=10,
        top_k=5):
    """
    Play `games` games; returns the run directory. `samples` and
    `top_k` configure the rollout policy.
    """

    if policy == "model" and not model:
        raise ValueError("--policy model needs --model")

    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    name = name or f"{time.strftime('%Y%m%d_%H%M%S')}_sim_{level}"
    run_dir = RUNS / name
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(json.dumps({
        "level": level, "games": games, "seed": seed, "solver": solver,
        "policy": policy, "model": str(model) if model else None,
        "rollout_samples": samples if policy == "rollout" else None,
        "rollout_top_k": top_k if policy == "rollout" else None,
        "workers": workers, "simulated": True,
    }, indent=2))

    model = str(model) if model else None
    jobs = [(level, seed, i, solver, policy, model, (samples, top_k))
            for i in range(1, games + 1)]
    wins = guesses = 0
    start = time.time()

    with open(run_dir / "games.jsonl", "w") as games_file, \
            open(run_dir / "guesses.jsonl", "w") as guesses_file, \
            Pool(workers) as pool:
        for i, (game, guess_lines) in enumerate(
            pool.imap(play_one, jobs, chunksize=8), start=1
        ):
            games_file.write(game + "\n")
            guesses_file.write(guess_lines)
            result = json.loads(game)
            wins += result["won"]
            guesses += result["guesses"]

            if verbose and (i % max(1, games // 10) == 0 or i == games):
                low, high = wilson_interval(wins, i)
                print(
                    f"{i:6d} games | won {wins / i:6.1%} "
                    f"[{low:.1%}, {high:.1%}] | "
                    f"{guesses / i:.2f} guesses/game | "
                    f"{i / (time.time() - start):.1f} games/s",
                    flush=True,
                )

    if verbose:
        print(f"results in {run_dir}")

    return run_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", choices=tuple(LEVELS), default="expert")
    parser.add_argument("--games", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--solver", choices=SOLVERS, default="exact")
    parser.add_argument("--policy", choices=POLICIES, default="solver")
    parser.add_argument("--model", default=None,
                        help="trained model (.joblib) for --policy model")
    parser.add_argument("--samples", type=int, default=10,
                        help="rollout policy: sampled layouts per guess")
    parser.add_argument("--top-k", type=int, default=5,
                        help="rollout policy: candidates per guess")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    with keep_awake():
        run(args.level, args.games, args.seed, args.solver, args.policy,
            args.model, args.workers, samples=args.samples, top_k=args.top_k)


if __name__ == "__main__":
    main()
