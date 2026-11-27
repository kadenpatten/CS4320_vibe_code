"""
Offline classic Minesweeper with the same interface as ClassicBrowser,
so ClassicBot plays it unchanged, thousands of games a minute.

Rules, matched to 1000mines.com classic standard mode:

* Mines are placed after the first click, uniformly among all other
  cells: the first click is always safe, but its neighbors are not
  protected. (On the site, a first click in the corner often opens a
  single number, so only the clicked cell is protected.)
* Opening a 0 flood-opens its neighbors, recursively.
* Opening a mine loses at once; the face turns "sad". Opening every
  non-mine cell wins; the face turns "glasses".
* Clicks on opened cells, and any click after the game ends, do nothing.

No-guessing mode is not simulated: generating guaranteed-solvable
boards needs a solver in the generator.
"""

import random

from observation.cells import UNKNOWN, MINE
from game.classic import LEVELS, ClassicState, bounded_board


NEIGHBORS = [(dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
             if (dx, dy) != (0, 0)]


class ClassicSimulator:
    def __init__(self, seed=None):
        self.rng = random.Random(seed)
        self.level = None
        self.mode = None
        self.total_mines = None
        self.width = self.height = 0

    @classmethod
    def custom(cls, width, height, mines, seed=None, level="custom"):
        """A board of any size, mines placed after the first click."""

        sim = cls(seed)
        sim.width, sim.height, sim.total_mines = width, height, mines
        sim.level, sim.mode = level, "standard"
        sim.new_game()
        return sim

    @classmethod
    def from_layout(cls, state, mines, level="custom"):
        """
        A game continuing from `state` (a ClassicState) with the given
        mine layout: the opened cells are copied, so the layout must be
        consistent with their numbers.
        """

        sim = cls.custom(state.width, state.height, state.total_mines,
                         level=level)
        sim.new_game(mines=mines)

        for cell, value in sim.values.items():
            shown = state.cell(cell)

            if shown is not None and shown >= 0:
                sim.values[cell] = shown
                sim.opened += 1

        return sim

    def clone(self):
        """Independent copy of the game so far (shares the fixed layout)."""

        sim = ClassicSimulator.__new__(ClassicSimulator)
        sim.__dict__.update(self.__dict__)
        sim.values = dict(self.values)
        sim.rng = random.Random(self.rng.random())
        return sim

    # --- Lifecycle (ClassicBrowser interface) --------------------------

    def open(self, level="expert", mode="standard"):
        self.set_level(level, mode)

    def set_level(self, level, mode="standard"):
        if level not in LEVELS:
            raise ValueError(f"level must be one of {tuple(LEVELS)}")
        if mode != "standard":
            raise NotImplementedError("only standard mode is simulated")

        self.width, self.height, self.total_mines = LEVELS[level]
        self.level, self.mode = level, mode
        self.new_game()

    def new_game(self, mines=None):
        """
        Start a new game. `mines` fixes the layout (a set of cells),
        otherwise mines are placed at random after the first click.
        """

        self.values = {
            (x, y): UNKNOWN
            for x in range(self.width) for y in range(self.height)
        }
        self.mines = None
        self.numbers = None
        self.lost = False
        self.won = False
        self.opened = 0

        if mines is not None:
            mines = set(mines)
            if not all(self._in_bounds(c) for c in mines):
                raise ValueError("mine outside the board")
            self.total_mines = len(mines)
            self._set_mines(mines)

    def settle(self):
        pass

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # --- Board ---------------------------------------------------------

    def _in_bounds(self, cell):
        x, y = cell
        return 0 <= x < self.width and 0 <= y < self.height

    def _neighbors(self, cell):
        x, y = cell
        for dx, dy in NEIGHBORS:
            n = (x + dx, y + dy)
            if self._in_bounds(n):
                yield n

    def _set_mines(self, mines):
        self.mines = mines
        self.numbers = {
            cell: sum(n in mines for n in self._neighbors(cell))
            for cell in self.values
        }

    def _place_mines(self, safe):
        others = [c for c in self.values if c != safe]
        self._set_mines(set(self.rng.sample(others, self.total_mines)))

    @property
    def over(self):
        return self.lost or self.won

    # --- Acting / reading ----------------------------------------------

    def reveal(self, cell):
        if not self._in_bounds(cell):
            raise ValueError(f"cell {cell} is off the board")

        if self.over or self.values[cell] != UNKNOWN:
            return

        if self.mines is None:
            self._place_mines(safe=cell)

        if cell in self.mines:
            self.values[cell] = MINE
            self.lost = True
            return

        stack = [cell]

        while stack:
            current = stack.pop()

            if self.values[current] != UNKNOWN:
                continue

            number = self.numbers[current]
            self.values[current] = number
            self.opened += 1

            if number == 0:
                stack.extend(
                    n for n in self._neighbors(current)
                    if self.values[n] == UNKNOWN
                )

        if self.opened == self.width * self.height - self.total_mines:
            self.won = True

    def read(self):
        face = "sad" if self.lost else "glasses" if self.won else "smile"

        return ClassicState(
            board=bounded_board(dict(self.values), self.width, self.height),
            width=self.width,
            height=self.height,
            total_mines=self.total_mines,
            mines_left=self.total_mines,
            seconds=0,
            face=face,
            unrecognized=(),
        )
