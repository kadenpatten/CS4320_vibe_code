"""
Compare two simulated runs played on the same boards (same level,
seed and number of games), game by game.

Usage:
    python compare_runs.py runs/<baseline> runs/<candidate>

Since both runs see identical boards, the comparison is paired:
McNemar's test only looks at the games one run won and the other lost.
"""

import argparse
import json
import math
from pathlib import Path


def load(run):
    run = Path(run)
    config = json.loads((run / "config.json").read_text())
    games = [json.loads(line) for line in open(run / "games.jsonl")]
    return config, games


def mcnemar_p(b, c):
    """Two-sided exact McNemar p-value for b vs c discordant games."""

    n = b + c
    if n == 0:
        return 1.0

    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def compare(baseline, candidate):
    """Paired comparison of two runs; returns a dict of statistics."""

    config_a, games_a = load(baseline)
    config_b, games_b = load(candidate)

    for key in ("level", "seed"):
        if config_a.get(key) != config_b.get(key):
            raise ValueError(f"runs differ in {key}: not the same boards")

    n = min(len(games_a), len(games_b))
    a = [g["won"] for g in games_a[:n]]
    b = [g["won"] for g in games_b[:n]]

    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    diff = (sum(b) - sum(a)) / n
    # Standard error of a paired difference in proportions.
    se = math.sqrt(only_a + only_b - (only_b - only_a) ** 2 / n) / n

    return {
        "games": n,
        "baseline_win_rate": sum(a) / n,
        "candidate_win_rate": sum(b) / n,
        "difference": diff,
        "difference_ci95": [diff - 1.96 * se, diff + 1.96 * se],
        "won_only_by_baseline": only_a,
        "won_only_by_candidate": only_b,
        "mcnemar_p": mcnemar_p(only_a, only_b),
    }


def report(stats, baseline="baseline", candidate="candidate"):
    low, high = stats["difference_ci95"]
    return "\n".join([
        f"games          {stats['games']}",
        f"baseline won   {stats['baseline_win_rate']:.2%}  ({baseline})",
        f"candidate won  {stats['candidate_win_rate']:.2%}  ({candidate})",
        f"difference     {stats['difference']:+.2%}  "
        f"(95% CI {low:+.2%} to {high:+.2%})",
        f"won by only one: baseline {stats['won_only_by_baseline']}, "
        f"candidate {stats['won_only_by_candidate']}; "
        f"McNemar p = {stats['mcnemar_p']:.2g}",
    ])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    args = parser.parse_args()

    try:
        stats = compare(args.baseline, args.candidate)
    except ValueError as error:
        raise SystemExit(str(error))

    print(report(stats, args.baseline, args.candidate))


if __name__ == "__main__":
    main()
