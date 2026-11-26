"""
Play 1000mines.com: observe -> solve -> click, until out of lives.
"""

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2

from observation.board import BoardState, classify_board
from observation.cells import UNKNOWN
from solver import DEFAULT_DENSITY, analyze, choose_moves
from game.memory import cells_in_loaded_chunks, merge


DEBUG = Path(__file__).resolve().parent.parent / "debug"


def save_capture(capture, label):
    """
    Save a capture in the same format as screenshot_board.js, so it can
    be inspected with inspect_board.py or added to the test data.
    """

    DEBUG.mkdir(exist_ok=True)
    stem = DEBUG / f"{label}_{time.strftime('%Y%m%d_%H%M%S')}"
    cv2.imwrite(str(stem.with_suffix(".png")), capture.image)
    metadata = {k: v for k, v in capture.metadata.items() if k != "loaded"}
    stem.with_suffix(".json").write_text(json.dumps(metadata, indent=2))

    return stem.with_suffix(".png")


@dataclass
class GameLog:
    safe_clicks: int = 0
    guesses: int = 0
    guess_probabilities: list = field(default_factory=list)
    lives_lost: int = 0
    misreads: int = 0
    events: list = field(default_factory=list)


class Bot:
    def __init__(self, browser, density=DEFAULT_DENSITY, verbose=True):
        self.browser = browser
        self.density = density
        self.verbose = verbose
        self.memory = BoardState()
        self.log = GameLog()
        self.status = None

    def say(self, message):
        self.log.events.append(message)

        if self.verbose:
            print(message, flush=True)

    # --- Observing -----------------------------------------------------

    def observe(self, retries=3):
        """
        Capture, classify and merge into memory. A capture that reads as
        impossible (a number contradicting its neighbors) is assumed to
        be a mid-animation frame and retaken.
        """

        for attempt in range(retries):
            capture = self.browser.capture()
            fresh = classify_board(capture, self.browser.geometry)
            contradictions = fresh.contradictions()

            if not contradictions:
                break

            self.log.misreads += 1
            time.sleep(0.1)
        else:
            path = save_capture(capture, "impossible")
            raise RuntimeError(
                f"board reads as impossible: {contradictions[:5]} "
                f"(capture saved to {path})"
            )

        cells = cells_in_loaded_chunks(
            capture, fresh.cells, self.browser.geometry
        )
        merge(self.memory, cells)

        previous = self.status
        self.status = self.browser.status()

        if previous and self.status.lives < previous.lives:
            self.log.lives_lost += previous.lives - self.status.lives
            self.say(f"  lost a life: {self.status.lives} left")

    def wait_for(self, cell, timeout=1.5):
        """Observe until `cell` is no longer unrevealed (or timeout)."""

        deadline = time.time() + timeout

        while True:
            self.observe()

            if self.memory.cells.get(cell) != UNKNOWN:
                return True

            if time.time() > deadline or self.status.over:
                return False

            time.sleep(0.05)

    # --- Acting --------------------------------------------------------

    def _nearest_first(self, cells):
        """Order cells greedily by distance, starting from the view."""

        remaining = list(cells)
        ordered = []
        current = None

        if remaining:
            # Start from whichever cell is currently on screen, if any.
            on_screen = [c for c in remaining if self.browser.is_clickable(c)]
            current = on_screen[0] if on_screen else remaining[0]

        while remaining:
            nearest = min(
                remaining,
                key=lambda c: abs(c[0] - current[0]) + abs(c[1] - current[1]),
            )
            ordered.append(nearest)
            remaining.remove(nearest)
            current = nearest

        return ordered

    def step(self):
        """
        Make progress: reveal every certainly-safe cell, or make one
        guess if there are none. Returns False when nothing can be done.
        """

        self.observe()

        if self.status.over:
            return False

        analysis = analyze(self.memory, self.density)
        moves = choose_moves(self.memory, analysis)

        if not moves:
            return False

        if moves[0].certain:
            for cell in self._nearest_first([m.cell for m in moves]):
                # Earlier clicks may have flood-opened it already.
                if self.memory.cells.get(cell) != UNKNOWN:
                    continue

                self.browser.reveal(cell)
                self.log.safe_clicks += 1
                self.wait_for(cell)

                if self.status.over:
                    return False

            self.say(
                f"safe clicks {self.log.safe_clicks:5d} | "
                f"score {self.status.score:6d} | lives {self.status.lives}"
            )
            return True

        move = moves[0]
        self.log.guesses += 1
        self.log.guess_probabilities.append(move.probability)
        self.say(
            f"guess #{self.log.guesses} at {move.cell}: "
            f"P(mine) = {move.probability:.3f}"
        )
        self.browser.reveal(move.cell)
        self.wait_for(move.cell)

        return not self.status.over

    def play(self, max_steps=None):
        """Play until the game ends (or `max_steps` steps)."""

        steps = 0

        while self.step():
            steps += 1

            if max_steps is not None and steps >= max_steps:
                break

        self.observe()
        self.say(
            f"stopped: score {self.status.score}, lives {self.status.lives}, "
            f"safe clicks {self.log.safe_clicks}, guesses {self.log.guesses}"
        )

        return self.status
