import pytest

from observation.cells import UNKNOWN, FLAG, MINE, OCCLUDED
from game.classic import ClassicState, bounded_board, parse_state
from game.classic_bot import board_rows, estimate_density
from solver import analyze, build_constraints


def make_state(rows, total_mines, face="smile"):
    """
    Build a ClassicState from text rows: '.' unopened, 'F' flag,
    '*' exploded mine, digits for numbers.
    """

    symbol = {".": UNKNOWN, "F": FLAG, "*": MINE}
    values = {
        (x, y): symbol[ch] if ch in symbol else int(ch)
        for y, row in enumerate(rows)
        for x, ch in enumerate(row)
    }
    width, height = len(rows[0]), len(rows)

    return ClassicState(
        board=bounded_board(values, width, height),
        width=width,
        height=height,
        total_mines=total_mines,
        mines_left=total_mines,
        seconds=0,
        face=face,
        unrecognized=(),
    )


@pytest.mark.parametrize("state, value", [
    ("closed", UNKNOWN),
    ("flagged", FLAG),
    ("empty", 0),
    ("3", 3),
    ("8", 8),
    ("bombExploded", MINE),
    ("bomb", MINE),          # guessed names for end-of-game states
    ("question", UNKNOWN),
    ("somethingNew", None),
])
def test_parse_state(state, value):
    assert parse_state(state) == value


def test_bounded_board_walls_are_occluded():
    board = bounded_board({(0, 0): UNKNOWN, (1, 0): 1}, 2, 1)

    assert board.get(-1, 0) == OCCLUDED
    assert board.get(2, -1) == OCCLUDED
    assert board.get(0, 1) == OCCLUDED
    assert len(board.cells) == 4 * 3


def test_edge_numbers_constrain_the_solver():
    """
    A 1 in the corner whose only unopened neighbor is (0, 0): without
    the wall ring the corner number would be skipped as an edge cell.
    """

    state = make_state([
        ".1",
        "11",
    ], total_mines=1)

    assert build_constraints(state.board)
    analysis = analyze(state.board, 0.5)
    assert analysis.mines == [(0, 0)]


def test_won_lost_over():
    playing = make_state(["..", "11"], total_mines=1)
    assert not playing.over and playing.started

    won = make_state([".1", "11"], total_mines=1, face="glasses")
    assert won.won and won.over and not won.lost

    lost = make_state(["*1", "1."], total_mines=1, face="sad")
    assert lost.lost and lost.over and not lost.won

    fresh = make_state(["..", ".."], total_mines=1)
    assert not fresh.started


def test_estimate_density_on_a_fresh_board():
    state = make_state(["...."] * 4, total_mines=4)
    _, density = estimate_density(state)

    assert density == pytest.approx(4 / 16)


def test_estimate_density_accounts_for_frontier_mines():
    """
    The left column holds exactly one mine (the 1s pin it), so the
    other two mines must be among the 9 unconstrained cells.
    """

    state = make_state([
        "1...",
        "1...",
        "1...",
        "....",
    ], total_mines=3)

    analysis, density = estimate_density(state)
    frontier = sum(analysis.probabilities.values())
    interior = state.count(UNKNOWN) - len(analysis.probabilities)

    assert frontier + density * interior == pytest.approx(3, abs=1e-3)


def test_board_rows_round_trip():
    rows = ["F1..", "*20."]
    assert board_rows(make_state(rows, total_mines=3)) == rows
