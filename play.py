"""
Play classic Minesweeper on 1000mines.com in Chrome and record results.

Usage:
    python play.py                                   # 1 expert game, visible
    python play.py --level beginner --games 50 --headless
    python play.py --mode no-guessing --games 10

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


RUNS = Path(__file__).resolve().parent / "runs"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", choices=tuple(LEVELS), default="expert")
    parser.add_argument("--mode", choices=MODES, default="standard")
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--solver", choices=SOLVERS, default="exact")
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()

    run_dir = RUNS / f"{time.strftime('%Y%m%d_%H%M%S')}_{args.level}"
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    wins = 0
    browser = ClassicBrowser(headless=args.headless)

    try:
        browser.open(args.level, args.mode)

        with open(run_dir / "games.jsonl", "a") as games, \
                open(run_dir / "guesses.jsonl", "a") as guesses:
            bot = ClassicBot(browser, guess_log=guesses, solver=args.solver)

            for i in range(1, args.games + 1):
                result = bot.play_game()
                games.write(result_json(result) + "\n")
                games.flush()
                wins += result.won

                if i % 10 == 0 or i == args.games:
                    print(f"--- {wins}/{i} won ({wins / i:.1%})", flush=True)
    finally:
        browser.close()

    print(f"results in {run_dir}")


if __name__ == "__main__":
    main()
