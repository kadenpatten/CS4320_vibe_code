"""Offline tests for the browser driver's pure logic (no network)."""

import numpy as np

from game.browser import GameStatus, parse_lives
from game.memory import cells_in_loaded_chunks, merge
from observation.board import BoardState
from observation.capture import BoardCapture
from observation.cells import UNKNOWN, FLAG, MINE, OCCLUDED
from observation.grid import GridGeometry


def test_parse_lives():
    assert parse_lives("♥♥♥") == 3
    assert parse_lives("♥") == 1
    assert parse_lives("♡×0") == 0
    assert parse_lives("♥×5") == 5


def test_game_over():
    assert GameStatus("beginner", 0, 0, 0, 0).over
    assert not GameStatus("beginner", 0, 0, 0, 1).over


def test_merge_takes_new_reveals():
    memory = BoardState({(0, 0): UNKNOWN, (1, 0): UNKNOWN})
    changed = merge(memory, {(0, 0): 3, (1, 0): UNKNOWN, (2, 0): 0})

    assert memory.cells == {(0, 0): 3, (1, 0): UNKNOWN, (2, 0): 0}
    assert changed == {(0, 0), (2, 0)}


def test_merge_never_unreveals():
    memory = BoardState({(0, 0): 2, (1, 0): MINE, (2, 0): 0})
    merge(memory, {(0, 0): UNKNOWN, (1, 0): UNKNOWN, (2, 0): UNKNOWN})

    assert memory.cells == {(0, 0): 2, (1, 0): MINE, (2, 0): 0}


def test_merge_keeps_value_under_new_sprite():
    memory = BoardState({(0, 0): 4})
    merge(memory, {(0, 0): OCCLUDED})

    assert memory.cells[(0, 0)] == 4


def test_merge_allows_unflagging():
    memory = BoardState({(0, 0): FLAG})
    merge(memory, {(0, 0): UNKNOWN})

    assert memory.cells[(0, 0)] == UNKNOWN


def test_cells_outside_loaded_chunks_are_dropped():
    # Bounding box covers chunks (0,0) and (1,0), but only (0,0) loaded.
    capture = BoardCapture(
        np.zeros((512, 1024, 4), np.uint8),
        {"chunk_size": 512, "min_chunk_x": 0, "max_chunk_x": 1,
         "min_chunk_y": 0, "max_chunk_y": 0, "loaded": [(0, 0)]},
    )
    geometry = GridGeometry()
    cells = {
        (0, 0): UNKNOWN,    # world x 24-49: chunk 0
        (19, 0): UNKNOWN,   # world x 499-524: straddles chunks 0 and 1
        (25, 0): UNKNOWN,   # world x 649-674: chunk 1
    }

    kept = cells_in_loaded_chunks(capture, cells, geometry)

    assert set(kept) == {(0, 0)}
