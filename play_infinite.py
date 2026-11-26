"""
Let the bot play infinite mode on 1000mines.com in Chrome.

Usage:
    python play_infinite.py                       # beginner, visible browser
    python play_infinite.py --level master --headless --max-steps 50
"""

import argparse

from game import LEVELS, Bot, Browser
from solver import DEFAULT_DENSITY


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", choices=LEVELS, default="beginner")
    parser.add_argument("--density", type=float, default=DEFAULT_DENSITY,
                        help="assumed mine density (affects guesses only)")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="stop after this many solve/guess steps")
    parser.add_argument("--keep-open", action="store_true",
                        help="leave the browser open after the game")
    args = parser.parse_args()

    browser = Browser(headless=args.headless)

    try:
        browser.open(args.level)
        bot = Bot(browser, density=args.density)
        bot.play(max_steps=args.max_steps)

        if args.keep_open:
            input("Press Enter to close the browser...")
    finally:
        browser.close()


if __name__ == "__main__":
    main()
