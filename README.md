# CS4320_vibe_code

A bot that plays Minesweeper on 1000mines.com, mainly **classic mode**
(fixed boards, win or lose). Infinite mode is also supported.

## Setup

```
python -m venv vibe_code_venv
vibe_code_venv\Scripts\activate
pip install -r requirements.txt
```

## Playing classic mode

```
python play.py                                   # 1 expert game, visible Chrome
python play.py --level beginner --games 50 --headless
python play.py --mode no-guessing --games 10
```

Levels: beginner (9x9, 10 mines), intermediate (16x16, 40), expert (30x16, 99).
Each run writes `runs/<timestamp>_<level>/`:

- `games.jsonl`: one line per game (won, guesses and their probabilities,
  share of the board opened, time);
- `guesses.jsonl`: one line per guess (the board as text, the cell, the
  solver's P(mine), whether it was a mine). This is training data for
  learning a better guess policy.

`game/classic.py` reads the board from the cells' `data-state` attributes
(what the page draws in each cell). The board is padded with a ring of
`OCCLUDED` cells so the solver treats the edges as walls. `game/classic_bot.py`
sets the density of unconstrained cells from the known mine total.

## Infinite mode

```
python play_infinite.py --level beginner
```

### Capturing a board

Go to 1000mines.com, choose **infinite mode**, play a bit,
then paste `screenshot_board.js` into the dev console. It downloads
`board_capture.png` and `board_capture.json`; put both in `data/`.

### Reading a board

```
python inspect_board.py board_capture1
```

This classifies every cell and writes `debug/<capture>_classified.png`, which
shows the predicted value in the top-left corner of each cell so it can be
checked by eye.

Cell values (`observation/cells.py`): `0`-`8` for revealed cells, plus
`UNKNOWN` (unrevealed), `FLAG`, `MINE` (exploded), and `OCCLUDED` (revealed,
but its value is hidden under a sprite). `observation/board.py` holds the
classified `BoardState` with neighbor/frontier helpers for a solver.

Classification works from pixels without templates:

- unrevealed cells are fully transparent;
- revealed cells' background alpha is 128 when blank, 153 when numbered
  (visible even around landmark sprites);
- digits are identified by color, since glyph shapes vary between machines.

Only digits 1-7 have been observed so far. An 8 will read as
`OCCLUDED` until its color is added to `DIGIT_RGB` in `observation/cells.py`.

## Solver

`solver/` turns a `BoardState` into moves:

```python
from solver import analyze, choose_moves

analysis = analyze(board, density=0.2)   # P(mine) per frontier cell
moves = choose_moves(board, analysis)    # all safe cells, else one best guess
```

Each revealed number gives a constraint on its unrevealed neighbors. Every
cell is modeled as a mine independently with probability `density`, which
makes separate frontier groups independent; each group is solved exactly by
weighted model counting (dynamic programming along the frontier, not
enumeration), in milliseconds even for frontiers of 400+ cells.

- **Certain moves don't depend on `density`**: a cell is called safe only if
  it is safe in every arrangement consistent with the numbers.
- **Guesses do**: unconstrained cells have probability `density`, and
  arrangements with more mines are weighted down accordingly.
  `DEFAULT_DENSITY = 0.2` is provisional until measured for the site.

`inspect_board.py` also writes `debug/<capture>_solver.png`: green cells are
certainly safe, red certain mines, and the rest show their mine probability
in percent.

## Tests

```
python -m pytest
```

`tests/golden/` holds hand-verified classifications of the captures in `data/`.
To add a capture, run `inspect_board.py <name>`, check the debug image, then
rerun with `--save-golden`.
