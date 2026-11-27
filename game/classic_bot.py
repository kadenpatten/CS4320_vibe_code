"""
Play classic games: read -> solve -> click until won or lost.

Every guess is recorded with the board it was made on and whether it
hit a mine, as training data for learning a better guess policy.
"""

import json
import time
from dataclasses import asdict, dataclass, field

from observation.cells import UNKNOWN, FLAG, MINE
from solver import analyze, analyze_counted, choose_moves


# How the bot computes probabilities:
#   "exact":   exact counting with the known mine total (default).
#   "density": independent mines at an estimated density (the original
#              approximation, kept for comparison).
SOLVERS = ("exact", "density")

DENSITY_ITERATIONS = 4
_MIN_DENSITY = 1e-4


def estimate_density(state, iterations=DENSITY_ITERATIONS):
    """
    Analyze the board, setting the density of unconstrained cells from
    the known mine total: (mines not expected on the frontier) divided
    by (unconstrained cells). Since the frontier's expected mine count
    itself depends on that density, iterate a few times.

    This approximates exact counting with a fixed total, which would
    weight each arrangement by the number of ways to place the rest of
    the mines among the unconstrained cells.

    Returns:
        (analysis, density)
    """

    unknown = state.count(UNKNOWN)
    mines = state.total_mines - state.count(FLAG) - state.count(MINE)
    density = min(max(mines / max(unknown, 1), _MIN_DENSITY), 1 - _MIN_DENSITY)
    analysis = analyze(state.board, density)

    for _ in range(iterations):
        interior = unknown - len(analysis.probabilities)

        if interior <= 0:
            break

        expected_frontier = sum(analysis.probabilities.values())
        new_density = (mines - expected_frontier) / interior
        new_density = min(max(new_density, _MIN_DENSITY), 1 - _MIN_DENSITY)

        if abs(new_density - density) < 1e-4:
            break

        density = new_density
        analysis = analyze(state.board, density)

    return analysis, density


def analyze_state(state, solver="exact"):
    """(analysis, density of unconstrained cells) by the chosen method."""

    if solver == "exact":
        analysis = analyze_counted(state.board, state.total_mines)
        return analysis, analysis.density

    if solver == "density":
        return estimate_density(state)

    raise ValueError(f"solver must be one of {SOLVERS}")


def board_rows(state):
    """Compact text board for logs: '.' unopened, 'F' flag, '*' mine, digits."""

    symbol = {UNKNOWN: ".", FLAG: "F", MINE: "*", 0: "0"}

    return [
        "".join(
            symbol.get(state.cell((x, y)), str(state.cell((x, y))))
            for x in range(state.width)
        )
        for y in range(state.height)
    ]


@dataclass
class GameResult:
    level: str
    mode: str
    won: bool
    safe_clicks: int = 0
    guesses: int = 0
    guess_probabilities: list = field(default_factory=list)
    opened_fraction: float = 0.0   # Share of non-mine cells opened.
    seconds: float = 0.0
    final_face: str = ""
    unrecognized_states: list = field(default_factory=list)
    lost_on_guess: bool = False    # The losing click was a guess.


class ClassicBot:
    def __init__(self, browser, verbose=True, guess_log=None, solver="exact",
                 policy=None):
        """
        Args:
            browser: an open ClassicBrowser (or ClassicSimulator).
            guess_log: optional writable text file; one JSON line is
                appended per guess.
            solver: "exact" or "density" (see SOLVERS).
            policy: optional guess policy (see ml.policies) with
                choose(state, analysis, default_move) -> Move. Without
                one, the solver's lowest-probability guess is used.
        """

        if solver not in SOLVERS:
            raise ValueError(f"solver must be one of {SOLVERS}")

        self.solver = solver
        self.policy = policy
        self.browser = browser
        self.verbose = verbose
        self.guess_log = guess_log
        self.game_index = 0

    def say(self, message):
        if self.verbose:
            print(message, flush=True)

    def _wait_for(self, cell, timeout=2.0):
        """Read until `cell` is no longer unopened (or timeout)."""

        deadline = time.time() + timeout

        while True:
            state = self.browser.read()

            if state.cell(cell) != UNKNOWN or state.over:
                return state

            if time.time() > deadline:
                return state

            time.sleep(0.01)

    def _record_guess(self, before, move, density, after):
        if self.guess_log is None:
            return

        self.guess_log.write(json.dumps({
            "game": self.game_index,
            "level": self.browser.level,
            "mode": self.browser.mode,
            "board": board_rows(before),
            "total_mines": before.total_mines,
            "cell": list(move.cell),
            "probability": move.probability,
            "density": density,
            "solver": self.solver,
            "hit_mine": after.lost,
        }) + "\n")
        self.guess_log.flush()

    def play_game(self):
        """Start a new game and play it to the end."""

        self.browser.new_game()
        self.game_index += 1

        if hasattr(self.policy, "start_game"):
            self.policy.start_game()

        return self.play_current()

    def play_current(self):
        """Play the game in progress (possibly already started) to the end."""

        result = GameResult(level=self.browser.level, mode=self.browser.mode,
                            won=False)
        unrecognized = set()
        start = time.time()
        state = self.browser.read()

        while not state.over:
            analysis, density = analyze_state(state, self.solver)
            moves = choose_moves(state.board, analysis)

            if not moves:
                raise RuntimeError("no move available on an unfinished board")

            if moves[0].certain:
                for move in moves:
                    # An earlier click may have flood-opened it already.
                    if state.cell(move.cell) != UNKNOWN:
                        continue

                    self.browser.reveal(move.cell)
                    result.safe_clicks += 1
                    state = self._wait_for(move.cell)

                    if state.over:
                        break
            else:
                move = moves[0]

                if self.policy is not None:
                    move = self.policy.choose(state, analysis, move)

                before = state
                self.browser.reveal(move.cell)
                state = self._wait_for(move.cell)
                result.lost_on_guess = state.lost
                result.guesses += 1
                result.guess_probabilities.append(round(move.probability, 4))
                self._record_guess(before, move, density, state)

            unrecognized.update(state.unrecognized)

        self.browser.settle()
        state = self.browser.read()
        unrecognized.update(state.unrecognized)

        safe_cells = state.width * state.height - state.total_mines
        opened = sum(
            1 for x in range(state.width) for y in range(state.height)
            if state.cell((x, y)) is not None and state.cell((x, y)) >= 0
        )

        result.won = state.won
        result.opened_fraction = round(opened / safe_cells, 4)
        result.seconds = round(time.time() - start, 2)
        result.final_face = state.face
        result.unrecognized_states = sorted(unrecognized)

        self.say(
            f"game {self.game_index}: {'WON ' if result.won else 'lost'} | "
            f"opened {result.opened_fraction:6.1%} | "
            f"guesses {result.guesses} "
            f"{[f'{p:.2f}' for p in result.guess_probabilities]} | "
            f"{result.seconds:.1f}s"
            + (f" | unrecognized {result.unrecognized_states}"
               if unrecognized else "")
        )

        return result


def result_json(result):
    return json.dumps(asdict(result))
