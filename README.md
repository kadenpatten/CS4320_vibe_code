# CS4320_vibe_code

A bot that plays infinite-mode Minesweeper on 1000mines.com.

## Setup

```
python -m venv vibe_code_venv
vibe_code_venv\Scripts\activate
pip install -r requirements.txt
```

## Capturing a board

Go to 1000mines.com, choose **infinite mode** (the only mode tested), play a bit,
then paste `screenshot_board.js` into the dev console. It downloads
`board_capture.png` and `board_capture.json`; put both in `data/`.

## Reading a board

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

## Tests

```
python -m pytest
```

`tests/golden/` holds hand-verified classifications of the captures in `data/`.
To add a capture, run `inspect_board.py <name>`, check the debug image, then
rerun with `--save-golden`.
