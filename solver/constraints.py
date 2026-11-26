"""
Turn a classified board into mine-count constraints.

Every revealed number whose neighborhood is fully captured says:
"exactly N - (known mines around me) of my unrevealed neighbors are
mines." Cells are treated as follows:

* FLAG, MINE      -> known mines.
* UNKNOWN         -> variables (mine or not).
* numbers, OCCLUDED -> revealed, so not mines. (OCCLUDED cells are
  revealed cells whose value is hidden; they add no constraint.)

Numbers on the edge of the capture are skipped, since some of their
neighbors aren't visible. Dropping a constraint can only lose
information, never produce a wrong deduction.
"""

from dataclasses import dataclass

from observation.board import NEIGHBOR_OFFSETS
from observation.cells import UNKNOWN, FLAG, MINE


class InconsistentBoard(ValueError):
    """The board admits no valid mine arrangement (likely a misread)."""


@dataclass(frozen=True)
class Constraint:
    cells: tuple   # Unrevealed cells, sorted.
    mines: int     # Exactly this many of them are mines.


def build_constraints(board):
    constraints = set()

    for (x, y), value in board.cells.items():
        if value < 0:
            continue

        neighbors = [(x + dx, y + dy) for dx, dy in NEIGHBOR_OFFSETS]

        if any(n not in board.cells for n in neighbors):
            continue

        unknown = []
        known_mines = 0

        for n in neighbors:
            state = board.cells[n]

            if state == UNKNOWN:
                unknown.append(n)
            elif state in (FLAG, MINE):
                known_mines += 1

        remaining = value - known_mines

        if not 0 <= remaining <= len(unknown):
            raise InconsistentBoard(
                f"cell {(x, y)} shows {value} with {known_mines} known "
                f"mines and {len(unknown)} unrevealed neighbors"
            )

        if unknown:
            constraints.add(Constraint(tuple(sorted(unknown)), remaining))

    return sorted(constraints, key=lambda c: c.cells)


def connected_components(constraints):
    """
    Group constraints that share cells. Under an independent-per-cell
    mine prior, separate groups are independent of each other.
    """

    parent = {}

    def find(cell):
        while parent[cell] != cell:
            parent[cell] = parent[parent[cell]]
            cell = parent[cell]
        return cell

    for constraint in constraints:
        for cell in constraint.cells:
            parent.setdefault(cell, cell)

        root = find(constraint.cells[0])

        for cell in constraint.cells[1:]:
            parent[find(cell)] = root

    groups = {}

    for constraint in constraints:
        groups.setdefault(find(constraint.cells[0]), []).append(constraint)

    return list(groups.values())
