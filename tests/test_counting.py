"""
Exact counting with a known mine total, checked against brute force.
"""

import random
from itertools import combinations

import pytest

from observation.cells import UNKNOWN
from game.classic import bounded_board
from game.simulator import ClassicSimulator
from solver import InconsistentBoard, analyze_counted, build_constraints
from tests.test_classic import make_state


def brute_force(board, total_mines):
    """P(mine) for every unknown cell, over all placements of the mines."""

    unknown = sorted(c for c, v in board.cells.items() if v == UNKNOWN)
    known = sum(1 for v in board.cells.values() if v in (-2, -3))
    constraints = build_constraints(board)
    remaining = total_mines - known

    hits = {c: 0 for c in unknown}
    total = 0

    for mines in combinations(unknown, remaining):
        mines = set(mines)

        if all(sum(c in mines for c in con.cells) == con.mines
               for con in constraints):
            total += 1
            for c in mines:
                hits[c] += 1

    return {c: hits[c] / total for c in unknown}


def random_board(seed, width=6, height=6, mines=7, max_unknown=18):
    """A partly solved simulator board with few enough unknowns to enumerate."""

    rng = random.Random(seed)
    sim = ClassicSimulator(seed=seed)
    sim.width, sim.height, sim.total_mines = width, height, mines
    sim.level, sim.mode = "custom", "standard"
    sim.new_game()
    sim.reveal((rng.randrange(width), rng.randrange(height)))

    while not sim.over:
        unknown = [c for c, v in sim.values.items() if v == UNKNOWN]
        if len(unknown) <= max_unknown:
            break
        safe = [c for c in unknown if c not in sim.mines]
        sim.reveal(rng.choice(safe))

    board = bounded_board(dict(sim.values), width, height)
    return board, mines


@pytest.mark.parametrize("seed", range(60))
def test_matches_brute_force(seed):
    board, mines = random_board(seed)

    if not any(v == UNKNOWN for v in board.cells.values()):
        pytest.skip("board finished")

    expected = brute_force(board, mines)
    analysis = analyze_counted(board, mines)

    for cell, p in expected.items():
        assert analysis.probability(cell) == pytest.approx(p, abs=1e-9), cell

    assert set(analysis.safe) == {c for c, p in expected.items() if p == 0}
    assert set(analysis.mines) == {c for c, p in expected.items() if p == 1}


def test_count_makes_interior_safe():
    """
    One row ". 1 . . .": the 1 puts a mine at (0, 0) or (2, 0). With
    1 mine in total, the cells away from the 1 are certainly safe.
    """

    state = make_state([".1..."], total_mines=1)
    analysis = analyze_counted(state.board, 1)

    assert analysis.safe == [(3, 0), (4, 0)]
    assert analysis.density == 0.0
    assert analysis.probability((0, 0)) == pytest.approx(1 / 2)
    assert analysis.probability((2, 0)) == pytest.approx(1 / 2)


@pytest.mark.parametrize("total, p_middle, p_side, p_interior", [
    # Frontier is {2} (1 mine) or {0, 4} (2 mines); interior is {5, 6}.
    # Total 2: {2}+one interior cell (2 ways) vs {0, 4} (1 way).
    (2, 2 / 3, 1 / 3, 1 / 3),
    # Total 1: only {2} fits, everything else is safe.
    (1, 1.0, 0.0, 0.0),
    # Total 3: {2}+both interior (1 way) vs {0, 4}+one interior (2 ways).
    (3, 1 / 3, 2 / 3, 2 / 3),
])
def test_total_reweights_frontier_arrangements(total, p_middle, p_side,
                                               p_interior):
    """
    One row: ". 1 . 1 . . ." The two 1s allow either one mine (the
    shared middle cell) or two (both sides). Independent-mine models
    weight these by density; the exact total weights them by how many
    ways the leftover mines fit in the interior.
    """

    state = make_state([".1.1..."], total_mines=total)
    analysis = analyze_counted(state.board, total)

    assert analysis.probability((2, 0)) == pytest.approx(p_middle)
    assert analysis.probability((0, 0)) == pytest.approx(p_side)
    assert analysis.probability((4, 0)) == pytest.approx(p_side)
    assert analysis.probability((5, 0)) == pytest.approx(p_interior)
    assert analysis.probability((6, 0)) == pytest.approx(p_interior)

    expected = brute_force(state.board, total)
    for cell, p in expected.items():
        assert analysis.probability(cell) == pytest.approx(p)


def test_fresh_board_is_uniform():
    state = make_state(["...."] * 4, total_mines=4)
    analysis = analyze_counted(state.board, 4)

    assert analysis.density == pytest.approx(0.25)
    assert analysis.safe == [] and analysis.mines == []


def test_wrong_total_is_inconsistent():
    state = make_state([
        ".1",
        "11",
    ], total_mines=2)   # only one unknown cell left for two mines

    with pytest.raises(InconsistentBoard):
        analyze_counted(state.board, 2)
