Test split: 20000 games per level, seeds 3000001-3020000; both policies play the same boards.

| Level | Solver | Model | Difference (95% CI) | Won only by solver / model | McNemar p |
|---|---|---|---|---|---|
| expert | 37.77% | 38.25% | +0.47% (-0.24% to +1.19%) | 2638 / 2733 | 0.2 |
| intermediate | 76.57% | 77.92% | +1.35% (+0.70% to +2.00%) | 2034 / 2304 | 4.4e-05 |
| beginner | 90.38% | 91.63% | +1.25% (+0.76% to +1.74%) | 1112 / 1362 | 5.4e-07 |
