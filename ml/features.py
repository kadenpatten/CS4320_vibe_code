"""
Guess candidates and their features.

When the solver finds no certain move, the bot must guess. The
candidates are every frontier cell that might be safe, plus one
representative of each kind of unconstrained ("interior") cell, since
interior cells of the same kind are interchangeable to the solver.

Each candidate is described by a fixed-length feature vector:
its exact mine probability, its neighborhood, a 5x5 patch of the board
around it, and global facts about the game. Cells outside the board
are walls (OCCLUDED in the padded board).
"""

import numpy as np

from observation.board import NEIGHBOR_OFFSETS
from observation.cells import UNKNOWN, FLAG, MINE, OCCLUDED

# Candidates whose mine probability exceeds the best by more than this
# are never considered (by the exploration policy or the model).
CANDIDATE_MARGIN = 0.10

PATCH_RADIUS = 2
_PATCH = [
    (dx, dy)
    for dy in range(-PATCH_RADIUS, PATCH_RADIUS + 1)
    for dx in range(-PATCH_RADIUS, PATCH_RADIUS + 1)
    if (dx, dy) != (0, 0)
]

WALL_CODE = -2.0
UNKNOWN_CODE = -1.0
MARKED_CODE = -3.0   # flag or exploded mine (the bot never flags)

FEATURE_NAMES = [
    # The cell itself
    "p_mine",
    "p_gap",                 # p_mine minus the best candidate's p_mine
    "is_frontier",
    "group_size",            # cells in its constraint group (0 if interior)
    "walls",                 # neighbors off the board (3 edge, 5 corner)
    "edge_distance",
    "unknown_neighbors",
    "number_neighbors",
    "frontier_neighbors",    # unknown neighbors that are constrained
    "neighbor_p_sum",        # expected mines among unknown neighbors
    "neighbor_p_max",
    "p_zero_approx",         # prod(1 - p) over unknown neighbors
    # The game
    "board_cells",           # width * height (one model serves all levels)
    "total_mines",
    "mines_left",
    "unknown_cells",
    "mine_density_left",     # mines_left / unknown_cells
    "interior_density",      # exact P(mine) of an interior cell
    "frontier_cells",
    "interior_cells",
    "opened_fraction",
    "candidates",
    # The 5x5 patch, row by row without the center: cell code and P(mine)
    *[f"patch_{dx}_{dy}" for dx, dy in _PATCH],
    *[f"patch_p_{dx}_{dy}" for dx, dy in _PATCH],
]

N_FEATURES = len(FEATURE_NAMES)


def _unknown_cells(state):
    return [
        c for c, v in state.board.cells.items()
        if v == UNKNOWN and state.in_bounds(c)
    ]


def _kind(state, frontier, cell):
    """What distinguishes one interior cell from another for features."""

    x, y = cell
    walls = unknown = 0
    near_frontier = False

    for dx, dy in NEIGHBOR_OFFSETS:
        v = state.board.cells.get((x + dx, y + dy))
        n = (x + dx, y + dy)
        walls += v == OCCLUDED
        unknown += v == UNKNOWN
        near_frontier |= n in frontier

    edge = min(x, y, state.width - 1 - x, state.height - 1 - y)

    return walls, unknown, near_frontier, min(edge, 3)


def candidates(state, analysis, margin=CANDIDATE_MARGIN):
    """
    Cells worth considering for a guess, sorted by (P(mine), cell):
    frontier cells and one cell of each interior kind, within `margin`
    of the lowest probability. Certain mines are excluded.
    """

    frontier = {
        c for c, p in analysis.probabilities.items()
        if state.cell(c) == UNKNOWN
    }
    options = [(analysis.probabilities[c], c) for c in frontier
               if analysis.probabilities[c] < 1.0]

    if analysis.density < 1.0:
        seen = set()

        for cell in sorted(_unknown_cells(state)):
            if cell in frontier:
                continue

            kind = _kind(state, frontier, cell)

            if kind not in seen:
                seen.add(kind)
                options.append((analysis.density, cell))

    if not options:
        return []

    best = min(p for p, _ in options)

    return [c for p, c in sorted(options) if p <= best + margin]


def features(state, analysis, cells, all_candidates=None):
    """
    Feature matrix (len(cells), N_FEATURES) as float32; NaN = not
    applicable. `all_candidates` is the full candidate list the cells
    were chosen from (defaults to `cells`); "p_gap" and "candidates"
    describe it.
    """

    if all_candidates is None:
        all_candidates = cells

    board = state.board.cells
    group_size = {}

    for group in analysis.groups:
        for cell in group:
            group_size[cell] = len(group)

    unknown = len(_unknown_cells(state))
    mines_left = state.total_mines - sum(
        1 for c, v in board.items() if v in (FLAG, MINE) and state.in_bounds(c)
    )
    frontier = sum(
        1 for c in analysis.probabilities if board.get(c) == UNKNOWN
    )
    opened = sum(
        1 for c, v in board.items() if v >= 0 and state.in_bounds(c)
    )
    safe_cells = state.width * state.height - state.total_mines

    def p(cell):
        return analysis.probability(cell)

    best = min((p(c) for c in all_candidates), default=0.0)
    rows = np.full((len(cells), N_FEATURES), np.nan, dtype=np.float32)

    for i, cell in enumerate(cells):
        x, y = cell
        walls = unknown_n = numbers = frontier_n = 0
        p_sum = p_max = 0.0
        p_zero = 1.0

        for dx, dy in NEIGHBOR_OFFSETS:
            n = (x + dx, y + dy)
            v = board.get(n)

            if v == OCCLUDED:
                walls += 1
            elif v == UNKNOWN:
                unknown_n += 1
                frontier_n += n in analysis.probabilities
                pn = p(n)
                p_sum += pn
                p_max = max(p_max, pn)
                p_zero *= 1.0 - pn
            elif v is not None and v > 0:
                numbers += 1

        own = [
            p(cell),
            p(cell) - best,
            float(cell in analysis.probabilities),
            group_size.get(cell, 0),
            walls,
            min(x, y, state.width - 1 - x, state.height - 1 - y),
            unknown_n,
            numbers,
            frontier_n,
            p_sum,
            p_max,
            p_zero,
            state.width * state.height,
            state.total_mines,
            mines_left,
            unknown,
            mines_left / max(unknown, 1),
            analysis.density,
            frontier,
            unknown - frontier,
            opened / safe_cells,
            len(all_candidates),
        ]

        codes, probs = [], []

        for dx, dy in _PATCH:
            n = (x + dx, y + dy)
            v = board.get(n, OCCLUDED)

            if v == OCCLUDED and not state.in_bounds(n):
                codes.append(WALL_CODE)
                probs.append(np.nan)
            elif v == UNKNOWN:
                codes.append(UNKNOWN_CODE)
                probs.append(p(n))
            elif v in (FLAG, MINE):
                codes.append(MARKED_CODE)
                probs.append(np.nan)
            else:
                codes.append(float(v))
                probs.append(np.nan)

        rows[i] = own + codes + probs

    return rows
