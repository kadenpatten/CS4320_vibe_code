"""
Remember the board across captures.

The page only keeps canvas chunks near the viewport, so a single
capture never shows the whole game. The bot keeps its own BoardState
and merges each new capture into it.
"""

import math

from observation.board import BoardState
from observation.cells import UNKNOWN, FLAG, OCCLUDED


def cells_in_loaded_chunks(capture, cells, geometry):
    """
    Keep only cells lying entirely inside chunks that were actually
    loaded. Missing chunks inside the capture's bounding box are blank
    and would otherwise read as unrevealed.
    """

    loaded = set(map(tuple, capture.metadata["loaded"]))
    size = capture.chunk_size
    kept = {}

    for cell, value in cells.items():
        x0, y0 = geometry.cell_to_world_pixel(*cell)
        x1, y1 = x0 + geometry.pitch, y0 + geometry.pitch
        chunks = {
            (math.floor(x / size), math.floor(y / size))
            for x in (x0, x1 - 1)
            for y in (y0, y1 - 1)
        }

        if chunks <= loaded:
            kept[cell] = value

    return kept


def merge(memory, fresh):
    """
    Update `memory` (a BoardState) in place from a fresh reading.

    Within one game a revealed cell never becomes unrevealed again, so
    a fresh UNKNOWN never overwrites a revealed value (it could only
    come from a rendering glitch). A flag can be removed, so FLAG may
    go back to UNKNOWN. A cell that a sprite later covers keeps the
    value read before it was covered.

    Returns the set of cells whose remembered value changed.
    """

    changed = set()

    for cell, value in fresh.items():
        old = memory.cells.get(cell)

        if old is not None and old not in (UNKNOWN, FLAG):
            if value == UNKNOWN or value == OCCLUDED:
                continue

        if old != value:
            memory.cells[cell] = value
            changed.add(cell)

    return changed
