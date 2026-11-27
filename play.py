"""
Play classic Minesweeper on 1000mines.com in Chrome and record results.

Usage:
    python play.py                                   # 1 expert game, visible
    python play.py --level beginner --games 50 --headless
    python play.py --mode no-guessing --games 10
    python play.py --policy solver --games 20        # guess the lowest P(mine)
    python play.py --keep-open                       # leave Chrome open at the end

--policy model (default) picks guesses with the trained model (--model,
default models/guess_model.joblib); --policy solver guesses the cell with
the lowest P(mine). Safe moves are the same either way.

Each run writes to runs/<timestamp>_<level>/:
    games.jsonl    one line per game (won, guesses, opened fraction, ...)
    guesses.jsonl  one line per guess: the board, the cell, the solver's
                   P(mine), and whether it was a mine (ML training data)

(Infinite mode lives in play_infinite.py.)
"""

import argparse
import json
import time
from pathlib import Path

from game.classic import LEVELS, MODES, ClassicBrowser
from game.classic_bot import SOLVERS, ClassicBot, result_json


ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
DEFAULT_MODEL = ROOT / "models" / "guess_model.joblib"


def make_policy(policy, model_path):
    if policy == "solver":
        return None

    from ml.model_io import load_model
    from ml.policies import ModelPolicy

    return ModelPolicy(load_model(model_path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", choices=tuple(LEVELS), default="expert")
    parser.add_argument("--mode", choices=MODES, default="standard")
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--solver", choices=SOLVERS, default="exact")
    parser.add_argument("--policy", choices=("solver", "model"),
                        default="model")
    parser.add_argument("--model", default=str(DEFAULT_MODEL),
                        help="trained model (.joblib) for --policy model")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--keep-open", action="store_true",
                        help="leave Chrome open after the last game until Enter")
    args = parser.parse_args()

    if args.keep_open and args.headless:
        print("note: --keep-open has no effect with --headless")
        args.keep_open = False

    if args.mode != "standard" and args.policy == "model":
        print("note: the model was trained on standard mode only")

    if args.policy == "solver":
        args.model = None

    # Load the model before opening Chrome, so a bad path fails fast.
    policy = make_policy(args.policy, args.model)

    run_dir = RUNS / f"{time.strftime('%Y%m%d_%H%M%S')}_{args.level}"
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    wins = 0
    browser = ClassicBrowser(headless=args.headless)

    try:
        browser.open(args.level, args.mode)

        with open(run_dir / "games.jsonl", "a") as games, \
                open(run_dir / "guesses.jsonl", "a") as guesses:
            bot = ClassicBot(browser, guess_log=guesses, solver=args.solver,
                             policy=policy)

            for i in range(1, args.games + 1):
                result = bot.play_game()
                games.write(result_json(result) + "\n")
                games.flush()
                wins += result.won

                if i % 10 == 0 or i == args.games:
                    print(f"--- {wins}/{i} won ({wins / i:.1%})", flush=True)

        print(f"results in {run_dir}")

        if args.keep_open:
            try:
                input("Press Enter to close Chrome...")
            except (EOFError, KeyboardInterrupt):
                pass
    finally:
        browser.close()


if __name__ == "__main__":
    main()
