import itertools
from pathlib import Path

import numpy as np
import pytest

from observation.board import BoardState
from observation.cells import UNKNOWN, FLAG, MINE, OCCLUDED
from solver.constraints import InconsistentBoard, build_constraints
from solver.solver import analyze, choose_moves


ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "tests" / "golden"


def make_board(rows):
    """
    Build a BoardState from strings. Legend:
        0-8  revealed number     .  unrevealed
        F    flag                *  exploded mine
        ?    occluded

    The pattern is surrounded by a ring of OCCLUDED cells: revealed
    non-mines that carry no number. That gives every number in the
    pattern a fully captured neighborhood without adding constraints,
    so the pattern is the whole puzzle.
    """

    symbols = {".": UNKNOWN, "F": FLAG, "*": MINE, "?": OCCLUDED}
    grid = [row.split() for row in rows]
    height, width = len(grid), len(grid[0])

    cells = {
        (x, y): OCCLUDED
        for x in range(-1, width + 1)
        for y in range(-1, height + 1)
    }

    for y, row in enumerate(grid):
        for x, ch in enumerate(row):
            cells[(x, y)] = symbols[ch] if ch in symbols else int(ch)

    return BoardState(cells)


def random_board(rng, size, density, clicks):
    """
    A random mine layout with some cells opened the way the game does
    (zeros flood open). Clicks land on random cells regardless of what
    is under them, and a clicked mine is shown as exploded, so which
    cells are visible carries no hidden information about the mines.

    Returns (BoardState, set of mine coordinates).
    """

    mines = rng.random((size, size)) < density
    padded = np.pad(mines, 1).astype(int)
    counts = sum(
        padded[1 + dy:1 + dy + size, 1 + dx:1 + dx + size]
        for dy in (-1, 0, 1) for dx in (-1, 0, 1)
    ) - mines

    state = np.full((size, size), UNKNOWN)

    for _ in range(clicks):
        y, x = rng.integers(0, size, 2)

        if mines[y, x]:
            state[y, x] = MINE
            continue

        stack = [(y, x)]

        while stack:
            cy, cx = stack.pop()

            if state[cy, cx] != UNKNOWN:
                continue

            state[cy, cx] = counts[cy, cx]

            if counts[cy, cx] == 0:
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < size and 0 <= nx < size:
                            stack.append((ny, nx))

    board = BoardState({
        (x, y): int(state[y, x]) for y in range(size) for x in range(size)
    })
    mine_cells = {(int(x), int(y)) for y, x in zip(*np.nonzero(mines))}

    return board, mine_cells


def brute_force(board, density):
    """P(mine) per constrained cell by enumerating every arrangement."""

    constraints = build_constraints(board)
    cells = sorted({c for con in constraints for c in con.cells})
    ratio = density / (1 - density)
    total = 0.0
    marginal = dict.fromkeys(cells, 0.0)

    for bits in itertools.product((0, 1), repeat=len(cells)):
        assignment = dict(zip(cells, bits))

        if all(sum(assignment[c] for c in con.cells) == con.mines
               for con in constraints):
            weight = ratio ** sum(bits)
            total += weight
            for c in cells:
                marginal[c] += weight * assignment[c]

    return {c: m / total for c, m in marginal.items()}


# --- Hand-made patterns -------------------------------------------------

def test_one_with_single_unknown_is_mine():
    analysis = analyze(make_board(["1 ."]))

    assert analysis.mines == [(1, 0)]
    assert analysis.safe == []


def test_flag_satisfies_number():
    analysis = analyze(make_board([
        ". F .",
        "1 1 1",
    ]))

    assert analysis.safe == [(0, 0), (2, 0)]
    assert analysis.mines == []


def test_exploded_mine_counts_as_known():
    analysis = analyze(make_board([
        ". * .",
        "1 1 1",
    ]))

    assert analysis.safe == [(0, 0), (2, 0)]


def test_one_two_one_pattern():
    """1-2-1 along a wall: mines under the 1s, middle safe."""

    analysis = analyze(make_board([
        ". . .",
        "1 2 1",
    ]))

    assert analysis.mines == [(0, 0), (2, 0)]
    assert analysis.safe == [(1, 0)]


def test_density_weights_arrangements():
    """
    a + b = 1 and b + c = 1: either {b} (1 mine) or {a, c} (2 mines).
    With r = p / (1 - p), P(b) = 1 / (1 + r) and P(a) = r / (1 + r).
    """

    board = make_board([
        ". . .",
        "1 ? 1",
    ])

    for density in (0.1, 0.2, 0.4):
        analysis = analyze(board, density)
        r = density / (1 - density)

        assert analysis.probability((1, 0)) == pytest.approx(1 / (1 + r))
        assert analysis.probability((0, 0)) == pytest.approx(r / (1 + r))
        assert analysis.probability((2, 0)) == pytest.approx(r / (1 + r))
        assert analysis.safe == [] and analysis.mines == []


def test_occluded_is_not_a_mine():
    analysis = analyze(make_board([
        "1 ?",
        "? .",
    ]))

    assert analysis.mines == [(1, 1)]


def test_edge_numbers_are_ignored():
    """A number missing neighbors (capture edge) must not constrain."""

    board = BoardState({(0, 0): 1, (1, 0): UNKNOWN})

    assert build_constraints(board) == []


def test_inconsistent_board_raises():
    with pytest.raises(InconsistentBoard):
        analyze(make_board(["3 ."]))


def test_inconsistent_group_raises():
    """Each number is satisfiable alone, but not together."""

    with pytest.raises(InconsistentBoard):
        analyze(make_board([
            ". .",
            "2 0",
        ]))


# --- Move choice --------------------------------------------------------

def test_choose_moves_returns_all_certain_cells():
    rng = np.random.default_rng(1)

    for _ in range(20):
        board, _ = random_board(rng, 20, 0.15, 3)
        analysis = analyze(board, 0.15)

        if analysis.safe:
            break
    else:
        pytest.fail("no board with safe cells generated")

    moves = choose_moves(board, analysis)

    assert all(m.certain for m in moves)
    assert {m.cell for m in moves} == set(analysis.safe)


def test_choose_moves_guesses_lowest_probability():
    # Outer cells 20%, middle 80%; the padding leaves no interior cells.
    moves = choose_moves(make_board([
        ". . .",
        "1 ? 1",
    ]), density=0.2)

    assert len(moves) == 1
    assert moves[0].cell in {(0, 0), (2, 0)}
    assert moves[0].probability == pytest.approx(0.2)
    assert not moves[0].certain


def test_choose_moves_guesses_interior_when_safer():
    """A "4" with 8 unknown neighbors puts them at 50%; the prior is 20%."""

    cells = {(x, y): UNKNOWN for x in range(-4, 5) for y in range(-4, 5)}
    cells[(0, 0)] = 4
    board = BoardState(cells)

    moves = choose_moves(board, density=0.2)
    ring = {(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)}

    assert len(moves) == 1
    assert moves[0].probability == pytest.approx(0.2)
    assert moves[0].cell not in ring
    # Closest available interior cell: two steps from the revealed "4".
    assert max(abs(moves[0].cell[0]), abs(moves[0].cell[1])) == 2


def test_choose_moves_with_nothing_unrevealed():
    assert choose_moves(make_board(["0 0"])) == []


# --- Randomized checks against ground truth ----------------------------

@pytest.mark.parametrize("seed", range(40))
def test_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    board, _ = random_board(rng, 7, 0.2, 2)
    constraints = build_constraints(board)
    cells = {c for con in constraints for c in con.cells}

    if not cells or len(cells) > 16:
        pytest.skip("frontier empty or too large to brute-force")

    for density in (0.15, 0.3):
        expected = brute_force(board, density)
        analysis = analyze(board, density)

        for cell, p in expected.items():
            assert analysis.probability(cell) == pytest.approx(p, abs=1e-9)


def test_deductions_are_sound():
    """Every certain call must be right on boards with known mines."""

    rng = np.random.default_rng(123)
    checked = 0

    for _ in range(200):
        density = rng.uniform(0.1, 0.3)
        board, mines = random_board(rng, 24, density, 4)
        analysis = analyze(board, density)

        assert not set(analysis.safe) & mines
        assert set(analysis.mines) <= mines
        checked += len(analysis.safe) + len(analysis.mines)

    assert checked > 1000  # Make sure the test exercised something.


def test_probabilities_are_calibrated():
    """
    Among frontier cells the solver calls uncertain, the predicted
    mine probabilities should match how often they really are mines.
    """

    rng = np.random.default_rng(7)
    density = 0.2
    predicted, actual = [], []

    for _ in range(300):
        board, mines = random_board(rng, 24, density, 4)
        analysis = analyze(board, density)

        for cell, p in analysis.probabilities.items():
            if 0.0 < p < 1.0:
                predicted.append(p)
                actual.append(cell in mines)

    predicted = np.array(predicted)
    actual = np.array(actual, dtype=float)

    # Overall: expected vs observed mine count, within 4 std devs.
    variance = (predicted * (1 - predicted)).sum()
    z = (actual.sum() - predicted.sum()) / np.sqrt(variance)
    assert abs(z) < 4, f"overall z = {z:.2f}"

    # Per probability band.
    for lo, hi in [(0.0, 0.15), (0.15, 0.35), (0.35, 0.65), (0.65, 1.0)]:
        band = (predicted > lo) & (predicted <= hi)
        if band.sum() < 100:
            continue
        p, a = predicted[band], actual[band]
        z = (a.sum() - p.sum()) / np.sqrt((p * (1 - p)).sum())
        assert abs(z) < 4, f"band {lo}-{hi}: z = {z:.2f}"


# --- Real captures -----------------------------------------------------

@pytest.mark.parametrize("name", [
    "board_capture", "board_capture1", "board_capture2", "board_capture3",
])
def test_real_captures_solve(name):
    board = BoardState.load(GOLDEN / f"{name}.json")
    analysis = analyze(board)
    moves = choose_moves(board, analysis)

    assert analysis.safe, "every capture so far has certain moves"
    assert all(m.certain for m in moves)
    assert all(board.cells[c] == UNKNOWN for c in analysis.safe)
    assert all(board.cells[c] == UNKNOWN for c in analysis.mines)
