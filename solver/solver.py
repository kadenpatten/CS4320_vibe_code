"""
Exact mine probabilities and move selection.

Model: on the infinite board every cell is a mine independently with
probability `density`. Given the constraints, the posterior weight of
a mine arrangement with k mines is proportional to r**k, where
r = density / (1 - density). Separate constraint groups are
independent, and cells not touched by any constraint keep the prior
probability `density`.

Certainty does not depend on the density: a cell is safe only if it
is a non-mine in every arrangement satisfying the constraints.
"""

import math
from bisect import bisect_right
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from observation.board import NEIGHBOR_OFFSETS
from observation.cells import UNKNOWN, FLAG, MINE
from solver.constraints import (
    InconsistentBoard,
    build_constraints,
    connected_components,
)


# Provisional. Not yet measured for 1000mines.com; it only affects
# guess choice, never which cells are certainly safe or mines.
DEFAULT_DENSITY = 0.2

# Guard against pathological groups; real frontiers stay far below.
MAX_STATES = 200_000

# Probabilities this close to 0 or 1 are rounding error, not risk.
EPSILON = 1e-9


@dataclass
class Analysis:
    density: float
    probabilities: dict = field(default_factory=dict)  # frontier cell -> P(mine)
    safe: list = field(default_factory=list)
    mines: list = field(default_factory=list)
    groups: list = field(default_factory=list)   # cells of each constraint group

    def probability(self, cell):
        """P(mine) for any unrevealed cell."""

        return self.probabilities.get(cell, self.density)


@dataclass(frozen=True)
class Move:
    cell: tuple
    probability: float   # Chance the cell is a mine.

    @property
    def certain(self):
        return self.probability == 0.0


def _variable_order(constraints):
    """
    Order cells so constraints are opened and closed quickly, keeping
    the counting state small: breadth-first along the frontier,
    starting from one end of it.
    """

    adjacency = {}

    for constraint in constraints:
        for cell in constraint.cells:
            adjacency.setdefault(cell, set()).update(constraint.cells)

    def bfs(start):
        order, seen, queue = [], {start}, deque([start])

        while queue:
            cell = queue.popleft()
            order.append(cell)

            for n in sorted(adjacency[cell] - seen):
                seen.add(n)
                queue.append(n)

        return order

    # The last cell reached from anywhere is near one end of the group.
    return bfs(bfs(min(adjacency))[-1])


def _group_marginals(constraints, ratio=1.0, by_count=False):
    """
    Weighted model counting over one constraint group.

    Cells are assigned one at a time. The state is the running mine
    count of every constraint that has started but not finished, so
    arrangements that agree on those counts are merged. Each state
    carries its total weight and, per cell, the weight of the
    arrangements in which that cell is a mine.

    With by_count=True the state also includes the number of mines
    placed so far, so arrangements with different mine totals are kept
    apart (needed when the board's total mine count is known).

    Returns:
        by_count=False: (cells, P(mine) array aligned with cells)
        by_count=True:  (cells, {k: (weight, mine-weight array)}) for
                        arrangements with exactly k mines in the group.
                        All weights share one unknown scale factor.
    """

    order = _variable_order(constraints)
    position = {cell: i for i, cell in enumerate(order)}
    n = len(order)

    positions = [sorted(position[c] for c in con.cells) for con in constraints]
    targets = [con.mines for con in constraints]
    first = [p[0] for p in positions]
    last = [p[-1] for p in positions]

    involving = [[] for _ in range(n)]
    starting = [[] for _ in range(n)]

    for k, pos in enumerate(positions):
        starting[first[k]].append(k)
        for p in pos:
            involving[p].append(k)

    def unassigned_after(k, i):
        return len(positions[k]) - bisect_right(positions[k], i)

    active = []
    # Key: (running counts of active constraints, mines placed so far).
    # The mine count stays 0 unless by_count is set.
    states = {((), 0): (1.0, np.zeros(n))}

    for i in range(n):
        current = active + starting[i]
        slot = {k: j for j, k in enumerate(current)}
        touched = [slot[k] for k in involving[i]]
        keep = [j for j, k in enumerate(current) if last[k] != i]
        padding = (0,) * len(starting[i])

        next_states = {}

        for (key, placed), (weight, marginal) in states.items():
            key = key + padding

            for is_mine in (0, 1):
                counts = list(key)
                feasible = True

                for j in touched:
                    counts[j] += is_mine
                    k = current[j]
                    missing = targets[k] - counts[j]

                    if missing < 0 or missing > unassigned_after(k, i):
                        feasible = False
                        break

                if not feasible:
                    continue

                factor = ratio if is_mine else 1.0
                new_weight = weight * factor
                new_marginal = marginal * factor

                if is_mine:
                    new_marginal[i] += new_weight

                new_key = (
                    tuple(counts[j] for j in keep),
                    placed + is_mine if by_count else 0,
                )

                if new_key in next_states:
                    w, m = next_states[new_key]
                    next_states[new_key] = (w + new_weight, m + new_marginal)
                else:
                    next_states[new_key] = (new_weight, new_marginal)

        if not next_states:
            raise InconsistentBoard("no mine arrangement fits the numbers")

        if len(next_states) > MAX_STATES:
            raise RuntimeError(
                f"constraint group too complex ({len(next_states)} states)"
            )

        # Rescale to avoid floating-point underflow on long frontiers.
        scale = max(w for w, _ in next_states.values())
        states = {
            k: (w / scale, m / scale) for k, (w, m) in next_states.items()
        }
        active = [current[j] for j in keep]

    if by_count:
        # Every constraint has closed, so only the mine count remains.
        return order, {placed: wm for (_, placed), wm in states.items()}

    (weight, marginal), = states.values()

    return order, marginal / weight


def analyze(board, density=DEFAULT_DENSITY):
    """Compute P(mine) for every constrained unrevealed cell."""

    if not 0.0 < density < 1.0:
        raise ValueError("density must be strictly between 0 and 1")

    ratio = density / (1.0 - density)
    analysis = Analysis(density)

    for group in connected_components(build_constraints(board)):
        cells, probabilities = _group_marginals(group, ratio)

        for cell, p in zip(cells, probabilities):
            p = float(p)

            if p < EPSILON:
                p = 0.0
                analysis.safe.append(cell)
            elif p > 1.0 - EPSILON:
                p = 1.0
                analysis.mines.append(cell)

            analysis.probabilities[cell] = p

    analysis.safe.sort()
    analysis.mines.sort()

    return analysis


def _log_comb(n, k):
    if k < 0 or k > n:
        return -math.inf

    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def _classify(analysis, cell, p):
    """Record P(mine) for a cell, snapping rounding error to 0 or 1."""

    if p < EPSILON:
        p = 0.0
        analysis.safe.append(cell)
    elif p > 1.0 - EPSILON:
        p = 1.0
        analysis.mines.append(cell)

    analysis.probabilities[cell] = p


def analyze_counted(board, total_mines):
    """
    Exact P(mine) for every unrevealed cell of a finite board that
    holds exactly `total_mines` mines (flags and exploded mines count).

    Every arrangement of the mines consistent with the numbers is
    equally likely. An arrangement putting k mines on the frontier
    leaves (remaining - k) mines for the I unconstrained ("interior")
    cells, which can be placed in C(I, remaining - k) ways. So each
    constraint group is counted by its number of mines, the groups are
    combined by convolution, and every frontier total k is weighted by
    C(I, remaining - k).

    Every UNKNOWN cell in `board` must be a real cell; classic boards
    are padded with OCCLUDED walls (see game.classic.bounded_board).

    Unlike analyze(), the returned `density` is the exact probability
    for interior cells. If the count makes the interior certain (all
    remaining mines are on the frontier, or none are), the interior
    cells are added to `safe` / `mines` too.

    Cells are called safe (or mines) when their probability is within
    EPSILON of 0 (or 1); with exact counting that is their true chance.
    """

    unknown = [c for c, v in board.cells.items() if v == UNKNOWN]
    known = sum(1 for v in board.cells.values() if v in (FLAG, MINE))
    remaining = total_mines - known

    if not 0 <= remaining <= len(unknown):
        raise InconsistentBoard(
            f"{remaining} mines left for {len(unknown)} unrevealed cells"
        )

    groups = [
        _group_marginals(group, by_count=True)
        for group in connected_components(build_constraints(board))
    ]
    constrained = {cell for cells, _ in groups for cell in cells}
    interior = [c for c in unknown if c not in constrained]

    # Mine-count distribution of each group, up to its own scale.
    distributions = []

    for cells, by_count in groups:
        distribution = np.zeros(len(cells) + 1)
        for k, (weight, _) in by_count.items():
            distribution[k] = weight
        distributions.append(distribution)

    # ways[K]: placements of the leftover mines in the interior when the
    # frontier holds K mines, scaled so the largest is 1.
    log_ways = np.array([
        _log_comb(len(interior), remaining - k)
        for k in range(len(constrained) + 1)
    ])

    if not np.isfinite(log_ways).any():
        raise InconsistentBoard("the mine total doesn't fit the board")

    ways = np.exp(log_ways - log_ways[np.isfinite(log_ways)].max())

    # prefix[g] / suffix[g]: count distribution of groups before g / from g on.
    prefix = [np.ones(1)]
    for distribution in distributions:
        prefix.append(np.convolve(prefix[-1], distribution))

    suffix = [np.ones(1)]
    for distribution in reversed(distributions):
        suffix.append(np.convolve(suffix[-1], distribution))
    suffix.reverse()

    frontier_total = prefix[-1]
    z = float(frontier_total @ ways)

    if z <= 0.0:
        raise InconsistentBoard("the mine total doesn't fit the numbers")

    analysis = Analysis(density=0.0)
    analysis.groups = [tuple(cells) for cells, _ in groups]

    for g, (cells, by_count) in enumerate(groups):
        others = np.convolve(prefix[g], suffix[g + 1])
        # weight[k]: total weight of everything else when this group has k mines.
        weight = np.array([
            others @ ways[k:k + len(others)] for k in range(len(cells) + 1)
        ])
        mine_weight = sum(m * weight[k] for k, (_, m) in by_count.items())

        for cell, p in zip(cells, mine_weight / z):
            _classify(analysis, cell, float(p))

    if interior:
        leftover = remaining - np.arange(len(frontier_total))
        expected = float((frontier_total * ways * leftover).sum()) / z
        density = expected / len(interior)

        if density < EPSILON or density > 1.0 - EPSILON:
            for cell in interior:
                _classify(analysis, cell, density)
            density = round(density)

        analysis.density = density

    analysis.safe.sort()
    analysis.mines.sort()

    return analysis


def _is_interior(board, analysis, cell):
    """Unrevealed, unconstrained, and with a fully captured neighborhood
    (so it isn't secretly next to a number we can't see)."""

    if board.cells.get(cell) != UNKNOWN or cell in analysis.probabilities:
        return False

    x, y = cell

    return all(
        (x + dx, y + dy) in board.cells for dx, dy in NEIGHBOR_OFFSETS
    )


def _interior_guess(board, analysis):
    """
    An unrevealed cell with no constraint on it (probability equals
    the density), as close as possible to the revealed area so the
    board stays connected and on screen. None if there isn't one.

    The closest such cells are two steps from a revealed cell (one
    step away would make them constrained), so that ring is searched
    first, which keeps this fast on large remembered boards.
    """

    ring = set()

    for (x, y), value in board.cells.items():
        if value >= 0:
            for dx in range(-2, 3):
                for dy in range(-2, 3):
                    if max(abs(dx), abs(dy)) == 2:
                        ring.add((x + dx, y + dy))

    candidates = [c for c in ring if _is_interior(board, analysis, c)]

    if not candidates:
        # Nothing next to the revealed area; take any interior cell.
        candidates = [
            c for c in board.cells if _is_interior(board, analysis, c)
        ]

    return min(candidates) if candidates else None


def choose_moves(board, analysis=None, density=DEFAULT_DENSITY):
    """
    Decide what to reveal next.

    Returns every certainly-safe cell if there are any. Otherwise
    returns a single guess: the unrevealed cell least likely to be a
    mine. Returns [] if no unrevealed cell is available.
    """

    if analysis is None:
        analysis = analyze(board, density)

    if analysis.safe:
        return [Move(cell, 0.0) for cell in analysis.safe]

    candidates = [
        (p, cell) for cell, p in analysis.probabilities.items() if p < 1.0
    ]

    interior = _interior_guess(board, analysis)

    if interior is not None:
        candidates.append((analysis.density, interior))

    if not candidates:
        return []

    p, cell = min(candidates)

    return [Move(cell, p)]
