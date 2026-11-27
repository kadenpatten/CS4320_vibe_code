# Results

All results so far, in the order they were obtained. Simulated results
can be reproduced with the commands given; live-site results cannot
(the site changes and isn't seeded).

Win-rate comparisons are **paired**: both policies play the same boards
(same seeds), and McNemar's test uses only the games that exactly one of
them won. Confidence intervals are 95%.

## 1. The simulator matches the live site

The bot played expert on 1000mines.com (100 games, headless Chrome), and the
same bot played 1000 simulated games. Both used the original density solver.

| | Live (100 games) | Simulator (1000 games) |
|---|---|---|
| Win rate | 39.0% (CI ≈ 30–49%) | 35.6% (CI 32.7–38.6%) |
| Guesses per game | 5.18 | 4.91 |
| Share of board opened | 68% | 64% |
| First click hit a mine | 0 / 100 | 0 / 1000 |
| Later guesses: mean predicted P(mine) vs. actual hit rate | 0.157 vs 0.146 | 0.153 vs 0.165 |

Conclusion: the simulator's rules match the site. In particular, the first
click is safe but its neighbors are not. The difference in win rate is
within noise. 109/109 live first clicks across all runs were safe.

Live, not reproducible: `python play.py --level expert --games 100 --headless`.

## 2. Exact counting beats the density approximation (solver baseline)

10,000 simulated expert games, seed 0.

| Solver | Win rate |
|---|---|
| Independent mines at an estimated density | 35.38% |
| Exact counting with the known mine total | **38.03%** |
| Difference | **+2.65** (CI +2.14 to +3.16), won only by density / exact: 207 / 472, p ≈ 1e-24 |

Exact counting is also faster (1.8 ms vs 4.0 ms per board on average). It is
checked against brute-force enumeration in `tests/test_counting.py`.

```
python simulate.py --level expert --games 10000 --seed 0 --solver density
python simulate.py --level expert --games 10000 --seed 0 --solver exact
python compare_runs.py runs/<density run> runs/<exact run>
```

## 3. Training data

100,000 training and 20,000 validation games per level, exploration ε = 0.25.
Train seeds start at 1,000,001 and validation seeds at 2,000,001
(`ml/seeds.py`). Only guesses that turned out safe are used for training.

| Level | Train rows (safe) | Validation rows (safe) | Win rate with exploration |
|---|---|---|---|
| Beginner | 202,555 (191,491) | 40,415 (38,172) | 88.9% |
| Intermediate | 268,140 (242,722) | 53,842 (48,858) | 74.6% |
| Expert | 475,639 (412,061) | 95,256 (82,506) | 36.4% |

Exploration costs some wins (expert 36.4% vs 38.0% without), as expected.
That is why ε is applied only during data generation.

## 4. Model v1: expert data only (superseded)

The first model was trained on expert data only, with 68 features (no board
size or mine count). It was evaluated on 5,000 test games per level.

Validation (expert): log-loss 0.654 vs 0.676 for logistic regression on
4 simple features and 0.686 for a constant; AUC 0.610.

| Level | Solver | Model v1 | Difference (CI) | p |
|---|---|---|---|---|
| Expert | 36.40% | 37.96% | +1.56 (+0.21 to +2.91) | 0.026 |
| Beginner | 90.26% | 81.10% | **−9.16** (−10.48 to −7.84) | 9e-42 |

Diagnosis:
- **Beginner:** the model opened every game at (3,3) instead of the corner.
  Guesses per game rose from 1.90 to 2.86. It had never seen a 9x9 board, and
  a corner opens an area far more often because it has only 3 neighbors.
- **Expert:** it guessed slightly riskier cells than the solver (mean
  P(mine) 0.183 vs 0.168) but needed fewer guesses (4.40 vs 4.65). That is
  the intended trade of risk for information.

Fix: one model trained on all levels, with board size and mine count as
features (v2). v1's metadata is in `model_v1_expert_only.json` and its
evaluation in `check_v1.md`. It can't be rerun with the current code, which
has 70 features.

## 5. Model v2: all levels (current model)

`models/guess_model.joblib`: `HistGradientBoostingClassifier`, 511 iterations,
846,274 training rows from all three levels.

Validation, all levels:

| Predictor | Log-loss | Brier | AUC |
|---|---|---|---|
| Constant (training win rate) | 0.655 | 0.231 | 0.500 |
| Logistic regression: p_mine, opened fraction, mines left, cells left | 0.559 | 0.190 | 0.745 |
| **Model** | **0.544** | **0.184** | **0.766** |

The most important features (by permutation) describe the game as a whole:
interior density, cells left, opened fraction. These predict the outcome but
are the same for every candidate at a decision. The cell-specific features
(p_mine, patch probabilities) matter less but are what drive the choice.

Test split: 20,000 games per level, seeds 3,000,001–3,020,000
(`results/evaluation.md`).

| Level | Solver | Model v2 | Difference (CI) | Won only by solver / model | p |
|---|---|---|---|---|---|
| Expert | 37.77% | 38.25% | +0.47 (−0.24 to +1.19) | 2638 / 2733 | 0.2 |
| Intermediate | 76.57% | 77.92% | **+1.35** (+0.70 to +2.00) | 2034 / 2304 | 4e-5 |
| Beginner | 90.38% | 91.63% | **+1.25** (+0.76 to +1.74) | 1112 / 1362 | 5e-7 |

```
python reproduce.py        # regenerates data, retrains, and reruns this table
python evaluate.py         # reruns only the evaluation with the committed model
```

Takeaways:
- Significant gains on beginner and intermediate. The beginner failure of v1
  is fixed.
- On expert the gain is not significant. v1's +1.56 came from a smaller
  sample, and its interval overlaps v2's. The combined model may have traded
  some expert performance for the smaller boards.
- The model policy plays about 4x slower in simulation (expert: 21 vs 97
  games/s), since it scores every candidate.

## 6. Rollout headroom: is there much more to gain? (validation seeds)

Before trying a stronger learner, we measured how much better any choice
among the top guesses could be. On 1,500 validation expert games (seeds
2,000,001–2,001,500), at each of the 6,818 guesses the solver's 5
lowest-probability candidates were each played out on the same 32 mine
layouts sampled from the exact posterior given the visible board (never
the true layout, which would leak the answer). Each playout continues
with the solver policy. A split-half estimator picks the best candidate
on 16 layouts and scores it on the other 16, so lucky candidates don't
inflate the estimate.

| Guesses | Decisions | Gain per game of choosing by rollouts (CI) |
|---|---|---|
| All | 6,818 | −1.6 points (−2.5 to −0.7) |
| Later guesses only (not the first click) | 5,318 | −0.3 points (−1.0 to +0.4) |

Always taking a fixed rank instead of the solver's choice (no selection,
so no winner's curse) is worse at every rank:

| Candidate rank (0 = solver's choice) | Later guesses: win-probability change (CI) | First click |
|---|---|---|
| 1 | −0.49 points (±0.20) | −1.09 (±0.61) |
| 2 | −0.37 (±0.21) | −1.79 (±0.62) |
| 3 | −1.17 (±0.23) | −3.52 (±0.61) |
| 4 | −1.40 (±0.23) | −4.07 (±0.60) |

Conclusion: on expert, the lowest-probability guess is already about as
good as any choice among the top candidates that this sample size can
find; any remaining gain is under about 1 win-rate point per game. We
therefore did not train on rollout labels (they would mostly be noise),
which is consistent with v2's non-significant expert gain. Headroom was
measured on expert only; beginner and intermediate, where v2 does gain,
were not measured.

```
python rollout_data.py --level expert --split validation --games 1500 --samples 32 --top-k 5   # ~2.8 h
python rollout_data.py --report data/training/rollouts_validation_expert.npz
```

## 7. Live check of the model policy

`play.py --policy model` on 1000mines.com, beginner, headless Chrome.
Live boards aren't seeded, so the two policies play different boards and
this is a sanity check, not a paired comparison.

| Policy | Live, 100 games | Simulator, 20,000 test games |
|---|---|---|
| Solver | 88% (CI ≈ 80–93%) | 90.38% |
| Model v2 | 93% (CI ≈ 86–97%) | 91.63% |

The model opens in the corner and behaves as in the simulator. An earlier
10-game smoke test won only 6; its four losses were three forced 50/50
guesses and one 11% guess, i.e. bad luck in a small sample.

## Caveat on the test split

The test split was used for both v1 (5,000 games) and v2. Any further model
selection should be judged on validation-seed games, with one final test
run at the end. Otherwise the reported test numbers would be biased by
choosing whatever happened to do well on those boards.
