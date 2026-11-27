"""
Sample complete mine layouts consistent with what's visible.

Each layout is drawn exactly from the posterior: every arrangement
consistent with the numbers and the mine total is equally likely.
Frontier cells are drawn one at a time from their exact conditional
probability (re-solving after each draw); once the frontier is fixed,
the remaining mines are uniform over the unconstrained cells.
"""

from observation.board import BoardState
from observation.cells import UNKNOWN, FLAG, MINE, OCCLUDED
from solver import analyze_counted


def sample_layout(state, rng, exclude=None):
    """
    A set of mine cells for the whole board, drawn uniformly from the
    layouts consistent with `state`.

    Args:
        state: ClassicState.
        rng: random.Random.
        exclude: optional cell that must not be a mine (e.g. a first
            click, which the game guarantees is safe).
    """

    cells = dict(state.board.cells)
    mines = {
        c for c, v in cells.items()
        if v in (FLAG, MINE) and state.in_bounds(c)
    }

    if exclude is not None:
        cells[exclude] = OCCLUDED   # known non-mine, no number

    board = BoardState(cells)
    analysis = analyze_counted(board, state.total_mines)

    frontier = sorted(
        c for c in analysis.probabilities if cells.get(c) == UNKNOWN
    )

    for cell in frontier:
        p = analysis.probability(cell)
        is_mine = p >= 1.0 or (p > 0.0 and rng.random() < p)

        if is_mine:
            cells[cell] = FLAG      # known mine
            mines.add(cell)
        else:
            cells[cell] = OCCLUDED  # known non-mine

        if 0.0 < p < 1.0:
            # The draw changes the other cells' probabilities.
            analysis = analyze_counted(board, state.total_mines)

    interior = sorted(
        c for c, v in cells.items()
        if v == UNKNOWN and state.in_bounds(c)
    )
    remaining = state.total_mines - len(mines)
    mines.update(rng.sample(interior, remaining))

    return mines
