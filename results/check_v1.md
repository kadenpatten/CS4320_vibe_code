Test split: 5000 games per level, seeds 3000001-3005000; both policies play the same boards.

| Level | Solver | Model | Difference (95% CI) | Won only by solver / model | McNemar p |
|---|---|---|---|---|---|
| expert | 36.40% | 37.96% | +1.56% (+0.21% to +2.91%) | 557 / 635 | 0.026 |
| beginner | 90.26% | 81.10% | -9.16% (-10.48% to -7.84%) | 814 / 356 | 9.1e-42 |
