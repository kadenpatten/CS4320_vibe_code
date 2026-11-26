# CS4320_vibe_code

A bot that plays Minesweeper on 1000mines.com, mainly **classic mode**
(fixed boards, win or lose). Infinite mode is also supported.

**The machine learning problem:** when no cell is provably safe, the bot
must guess. An exact solver gives every cell's mine probability, but the
safest cell isn't always the best guess: some cells are more likely to open
up the board. We learn, from simulated self-play, a model of
P(win | the guessed cell is safe), and guess the cell maximizing
P(safe) × P(win | safe). Success is measured as win rate against the exact
solver's lowest-probability guess, on the same simulated boards.

## Results so far

Win rates on 20,000 simulated test boards per level. Both policies play the
same boards; the full write-up is in [`results/RESULTS.md`](results/RESULTS.md).

| Level | Exact solver | Solver + learned guesses | Difference (95% CI) |
|---|---|---|---|
| Expert (30x16, 99 mines) | 37.77% | 38.25% | +0.47 (−0.24 to +1.19), not significant |
| Intermediate (16x16, 40) | 76.57% | 77.92% | **+1.35** (+0.70 to +2.00) |
| Beginner (9x9, 10) | 90.38% | 91.63% | **+1.25** (+0.76 to +1.74) |

Before any ML, replacing the original density approximation with exact
mine counting raised expert from 35.4% to 38.0% (10,000 paired games). The
simulator was checked against the live site: 39/100 expert games won live,
vs 35.6% over 1000 simulated games.

## Setup

Python 3.12. Exact package versions are pinned in `requirements.txt`.

```
python -m venv vibe_code_venv
vibe_code_venv\Scripts\activate          (Linux/macOS: source vibe_code_venv/bin/activate)
pip install -r requirements.txt
python -m pytest                         # all tests should pass
```

Chrome is only needed to play on the live site (`play.py`); training and
evaluation run entirely in the simulator.

## Reproducing the results

```
python reproduce.py            # full pipeline
python reproduce.py --quick    # small smoke test (separate output files)
```

This runs, in order (each step can also be run on its own):

1. `generate_data.py`: self-play data for each level, for the train and
   validation splits (`data/training/<split>_<level>.npz`).
2. `train.py`: fits the model (`models/guess_model.joblib`, plus
   `models/guess_model.json` with settings, data summary and validation
   metrics).
3. `evaluate.py`: test-split games per level for the solver and the model on
   identical boards, compared game by game
   (`results/evaluation.md` / `.json`).

Everything is seeded. Game *i* of a split uses seed `split seed + i`
(`ml/seeds.py`: train 1,000,000, validation 2,000,000, test 3,000,000). The
exploration randomness is seeded from the game seed, so outputs don't depend
on the number of worker processes. A trained model is committed in `models/`,
so `python evaluate.py` alone checks the reported numbers.

### How the data and model work

- **Decisions:** every forced guess. `ml/features.py` lists the candidates:
  frontier cells within 0.10 of the lowest mine probability, plus one
  unconstrained cell of each kind.
- **Exploration:** during data generation the bot takes the solver's guess,
  or with probability 0.25 a random candidate (`ml/policies.py`,
  `ExplorePolicy`). Without this, the data would only ever show the solver's
  own choice.
- **Rows:** one per guess, with 70 features for the chosen cell:
  - its exact P(mine) and how far that is above the best candidate;
  - its neighborhood (walls, unknown and numbered neighbors, the neighbors'
    probabilities);
  - a 5x5 patch of cell values and probabilities around it;
  - the game state (board size, mines and cells left, frontier size).
- **Label:** whether the game was won. Only guesses that turned out safe are
  used, since the solver already gives P(safe) exactly.
- **Model:** scikit-learn `HistGradientBoostingClassifier`, fixed
  `random_state`, early stopping on an internal split.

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
`OCCLUDED` cells so the solver treats the edges as walls.

Classic boards have a known mine total, so the bot uses
`solver.analyze_counted`, which gives exact probabilities. Each constraint
group is counted by its number of mines, the groups are combined by
convolution, and each frontier total k is weighted by C(interior cells,
mines left - k). `--solver density` selects the older independent-mine
approximation.

| Expert, 10,000 simulated games (seed 0) | Win rate |
|---|---|
| `--solver density` | 35.4% |
| `--solver exact` | 38.0% (+2.65 points, paired 95% CI +2.1 to +3.2) |

`python compare_runs.py runs/<a> runs/<b>` compares two runs played on the same
boards (same level and seed) game by game.

## Simulator

```
python simulate.py --level expert --games 10000          # uses all but one core
python simulate.py --level beginner --games 1000 --seed 7
```

`game/simulator.py` implements classic rules offline (first click safe,
mines placed uniformly among the other cells, zeros flood-open) behind the
same interface as `ClassicBrowser`, so `ClassicBot` plays it unchanged.
Runs go to `runs/<timestamp>_sim_<level>/` in the same format as `play.py`,
and print win rates with 95% confidence intervals. Game *i* uses seed
`seed + i`, so runs are reproducible. Only standard mode is simulated.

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
