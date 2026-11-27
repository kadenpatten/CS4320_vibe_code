"""
Evaluate a trained guess model against the solver baseline.

Usage:
    python evaluate.py                                  # models/guess_model.joblib
    python evaluate.py --games 20000 --levels expert intermediate beginner

For each level, the baseline (exact solver, lowest-probability guess)
and the model policy play the same test-split boards (ml/seeds.py), and
the runs are compared game by game (compare_runs.py).

Writes results/evaluation.json and results/evaluation.md.
"""

import argparse
import json
import time
from pathlib import Path

from compare_runs import compare, report
from game.classic import LEVELS
from keep_awake import keep_awake
from ml.seeds import TEST_SEED
from simulate import run


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(ROOT / "models" / "guess_model.joblib"))
    parser.add_argument("--games", type=int, default=20_000)
    parser.add_argument("--levels", nargs="+", choices=tuple(LEVELS),
                        default=["expert", "intermediate", "beginner"])
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--out", default=str(RESULTS / "evaluation"))
    args = parser.parse_args()

    with keep_awake():
        evaluate(args)


def evaluate(args):
    stamp = time.strftime("%Y%m%d_%H%M%S")
    rows = {}

    for level in args.levels:
        runs = {}

        for policy in ("solver", "model"):
            print(f"== {level}: {policy}", flush=True)
            runs[policy] = run(
                level=level, games=args.games, seed=TEST_SEED,
                policy=policy, model=args.model if policy == "model" else None,
                workers=args.workers, name=f"{stamp}_eval_{level}_{policy}",
            )

        stats = compare(runs["solver"], runs["model"])
        stats["runs"] = {k: str(v.relative_to(ROOT)) for k, v in runs.items()}
        rows[level] = stats
        print(report(stats, "solver", "model"), flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps({
        "model": args.model, "games_per_level": args.games,
        "test_seed": TEST_SEED, "levels": rows,
    }, indent=2))

    lines = [
        f"Test split: {args.games} games per level, seeds "
        f"{TEST_SEED + 1}-{TEST_SEED + args.games}; both policies play the "
        "same boards.",
        "",
        "| Level | Solver | Model | Difference (95% CI) | Won only by solver / model | McNemar p |",
        "|---|---|---|---|---|---|",
    ]

    for level, s in rows.items():
        low, high = s["difference_ci95"]
        lines.append(
            f"| {level} | {s['baseline_win_rate']:.2%} | "
            f"{s['candidate_win_rate']:.2%} | {s['difference']:+.2%} "
            f"({low:+.2%} to {high:+.2%}) | {s['won_only_by_baseline']} / "
            f"{s['won_only_by_candidate']} | {s['mcnemar_p']:.2g} |"
        )

    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print(f"wrote {out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
