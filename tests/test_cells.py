from pathlib import Path

import numpy as np
import pytest

from observation.board import BoardState, classify_board
from observation.capture import load_capture
from observation.cells import (
    UNKNOWN,
    FLAG,
    MINE,
    OCCLUDED,
    classify_tile,
)
from observation.grid import GridGeometry


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
GOLDEN = ROOT / "tests" / "golden"

CAPTURES = [
    "board_capture",
    "board_capture1",
    "board_capture2",
    "board_capture3",
]


@pytest.fixture(scope="module")
def cells():
    """Cell crops from both captures, keyed by (capture, x, y)."""

    geometry = GridGeometry()
    result = {}

    for name in CAPTURES:
        capture = load_capture(DATA / f"{name}.png", DATA / f"{name}.json")

        for (x, y), tile in geometry.extract_cells(capture).items():
            result[(name, x, y)] = tile

    return result


@pytest.mark.parametrize("name", CAPTURES)
def test_matches_golden(name):
    """
    Full-board regression test. The golden files were checked by eye
    against debug/<capture>_classified.png; regenerate them with
    `python inspect_board.py <capture> --save-golden` only after
    re-checking that image.
    """

    capture = load_capture(DATA / f"{name}.png", DATA / f"{name}.json")
    board = classify_board(capture)
    expected = BoardState.load(GOLDEN / f"{name}.json")

    wrong = {
        coords: (expected.cells.get(coords), value)
        for coords, value in board.cells.items()
        if expected.cells.get(coords) != value
    }

    assert set(board.cells) == set(expected.cells)
    assert not wrong, f"(expected, got) per cell: {wrong}"


@pytest.mark.parametrize("key, expected", [
    (("board_capture", -1, -12), 1),
    (("board_capture", -1, -10), 2),
    (("board_capture", 0, -5), 0),
    (("board_capture", 30, 1), FLAG),
    (("board_capture", 20, 20), MINE),
    (("board_capture", 19, 21), MINE),
    # Numbers with explosion sparks on their edges.
    (("board_capture", 20, 19), 2),
    (("board_capture", 20, 21), 2),
    # Blank cells underneath landmark sprites.
    (("board_capture", 5, 15), 0),
    (("board_capture1", 3, 2), 0),
    # A "1" rendered by a different machine (different glyph shape).
    (("board_capture1", -1, -5), 1),
    (("board_capture2", 5, 16), 6),
    # Numbers wedged between explosions.
    (("board_capture2", 6, 14), 5),
    (("board_capture2", 1, 16), 4),
    # Entirely under a landmark: no background visible at all.
    (("board_capture2", 11, 18), OCCLUDED),
    # 7s (black, like sprite outlines), each with explosion sparks on it.
    (("board_capture3", -24, -9), 7),
    (("board_capture3", -17, -6), 7),
    (("board_capture3", 4, 7), 7),
])
def test_known_cells(cells, key, expected):
    assert classify_tile(cells[key]) == expected


def test_pale_yellow_landmark_is_not_an_explosion():
    """
    board_capture4 was taken by the bot on the live site. An obelisk
    sprite (pale yellow) over blank cells used to read as exploded
    mines, giving 0s that touched "mines".
    """

    capture = load_capture(
        DATA / "board_capture4.png", DATA / "board_capture4.json"
    )
    board = classify_board(capture)

    assert [board.get(50, y) for y in (-55, -54, -53)] == [0, 0, 0]
    assert MINE not in board.cells.values()
    assert board.contradictions() == []


@pytest.mark.parametrize("name", CAPTURES)
def test_no_contradictions(name):
    """Every number must be consistent with the mines around it."""

    capture = load_capture(DATA / f"{name}.png", DATA / f"{name}.json")

    assert classify_board(capture).contradictions() == []


def test_contradictions_detects_misread():
    board = BoardState({
        (x, y): 0 for x in range(-1, 2) for y in range(-1, 2)
    })
    board.cells[(0, 0)] = 2  # A "2" with no possible mines around it.

    assert board.contradictions() == [((0, 0), 2, 0, 0)]


def test_transparent_is_unknown():
    assert classify_tile(np.zeros((24, 24, 4), np.uint8)) == UNKNOWN


def test_robust_to_browser_noise(cells):
    """The browser perturbs pixels by +/-2; classification must not care."""

    rng = np.random.default_rng(0)

    for key in [("board_capture", -1, -12), ("board_capture", 0, -5),
                ("board_capture", 30, 1)]:
        tile = cells[key]
        expected = classify_tile(tile)

        noise = rng.integers(-3, 4, size=tile.shape)
        noise[..., 3] = 0
        noisy = np.clip(tile.astype(int) + noise, 0, 255).astype(np.uint8)

        assert classify_tile(noisy) == expected


def test_covered_digit_is_occluded(cells):
    """A numbered cell with its digit painted over must not be guessed."""

    tile = cells[("board_capture", -1, -12)].copy()  # a "1"
    tile[4:18, 7:17, :3] = (69, 174, 245)            # landmark orange (BGR)
    tile[4:18, 7:17, 3] = 255

    assert classify_tile(tile) == OCCLUDED


def test_unseen_digit_color_is_occluded(cells):
    """
    Digits whose colors have not been observed yet (8) must come
    out OCCLUDED rather than being misread as a known digit.
    """

    tile = cells[("board_capture", -1, -12)].copy()  # a "1"
    rgb = tile[..., 2::-1].astype(int)
    ink = np.abs(rgb - 153).max(axis=2) > 30
    tile[ink, :3] = (255, 0, 255)  # bright magenta, unlike any digit

    assert classify_tile(tile) == OCCLUDED


def test_frontier_and_neighbors():
    board = BoardState({
        (0, 0): 1, (1, 0): UNKNOWN, (2, 0): UNKNOWN,
        (0, 1): 0, (1, 1): FLAG,
    })

    assert set(board.neighbors(0, 0)) == {(1, 0), (0, 1), (1, 1)}
    assert board.frontier() == [(1, 0)]
    assert board.known_mines() == [(1, 1)]
