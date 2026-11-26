import json
from dataclasses import dataclass, field
from pathlib import Path

from observation.cells import (
    UNKNOWN,
    FLAG,
    MINE,
    classify_tile,
)
from observation.grid import GridGeometry


NEIGHBOR_OFFSETS = [
    (dx, dy)
    for dy in (-1, 0, 1)
    for dx in (-1, 0, 1)
    if (dx, dy) != (0, 0)
]


@dataclass
class BoardState:
    """
    Classified board, keyed by global cell coordinates.

    Cells outside the captured area are simply absent; they are
    not the same as UNKNOWN (unrevealed) cells.
    """

    cells: dict = field(default_factory=dict)

    def get(self, x, y, default=None):
        return self.cells.get((x, y), default)

    def neighbors(self, x, y):
        """Coordinates of the captured neighbors of (x, y)."""

        return [
            (x + dx, y + dy)
            for dx, dy in NEIGHBOR_OFFSETS
            if (x + dx, y + dy) in self.cells
        ]

    def numbered_cells(self):
        """Revealed cells showing a number 1-8."""

        return [c for c, v in self.cells.items() if v > 0]

    def frontier(self):
        """
        Unrevealed cells adjacent to at least one revealed number,
        i.e. the cells a solver can reason about.
        """

        result = set()

        for x, y in self.numbered_cells():
            for n in self.neighbors(x, y):
                if self.cells[n] == UNKNOWN:
                    result.add(n)

        return sorted(result)

    def known_mines(self):
        return [c for c, v in self.cells.items() if v in (FLAG, MINE)]

    def contradictions(self):
        """
        Numbered cells that are impossible given their neighbors: fewer
        mines could exist around them than the number says, or more
        known mines surround them than it allows. A correct reading
        never has any, so a non-empty result means a misread cell.

        Cells on the edge of the capture are skipped, since some of
        their neighbors are not visible.

        Returns:
            List of (coords, number, known_mines, possible_mines).
        """

        result = []

        for (x, y), value in self.cells.items():
            if value < 0:
                continue

            neighbors = [
                (x + dx, y + dy) for dx, dy in NEIGHBOR_OFFSETS
            ]

            if any(n not in self.cells for n in neighbors):
                continue

            values = [self.cells[n] for n in neighbors]
            known = sum(v in (FLAG, MINE) for v in values)
            # OCCLUDED cells are revealed, so they cannot be mines.
            possible = known + sum(v == UNKNOWN for v in values)

            if not known <= value <= possible:
                result.append(((x, y), value, known, possible))

        return result

    def to_json(self):
        return {f"{x},{y}": v for (x, y), v in sorted(self.cells.items())}

    @classmethod
    def from_json(cls, data):
        cells = {}

        for key, value in data.items():
            x, y = key.split(",")
            cells[(int(x), int(y))] = value

        return cls(cells)

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_json(), indent=0))

    @classmethod
    def load(cls, path):
        return cls.from_json(json.loads(Path(path).read_text()))


def classify_board(capture, geometry=None):
    """Classify every complete cell in a capture."""

    geometry = geometry or GridGeometry()

    return BoardState({
        coords: classify_tile(tile)
        for coords, tile in geometry.extract_cells(capture).items()
    })
