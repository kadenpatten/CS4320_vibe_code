"""
Train the guess model: P(win | the guessed cell was safe).

Usage:
    python train.py          # data/training/{train,validation}_<level>.npz, all levels
    python train.py --train a.npz b.npz --validation c.npz --out models/x

One model is trained on all levels together (board size and mine count
are features); an expert-only model picked bad first clicks on beginner.

Only rows whose click was safe are used; the solver supplies P(safe)
exactly, so the model only has to learn how much a safe click helps.
At play time the bot picks the candidate maximizing P(safe) * P(win | safe)
(ml.policies.ModelPolicy).

Writes <out>.joblib (the fitted model) and <out>.json (settings, data
summary, validation metrics, feature importances).
"""

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from game.classic import LEVELS
from ml.features import FEATURE_NAMES


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "training"
MODELS = ROOT / "models"

RANDOM_STATE = 0

PARAMS = dict(
    learning_rate=0.05,
    max_iter=1000,
    max_leaf_nodes=31,
    min_samples_leaf=100,
    l2_regularization=1.0,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=30,
    random_state=RANDOM_STATE,
)


def load(paths):
    """Safe-click rows of one or more data files: (x, won)."""

    xs, ys = [], []

    for path in paths:
        data = np.load(path)

        if list(data["feature_names"]) != FEATURE_NAMES:
            raise SystemExit(
                f"{path} was made with different features; regenerate it"
            )

        safe = data["safe"] == 1
        xs.append(data["x"][safe])
        ys.append(data["won"][safe].astype(int))

    return np.concatenate(xs), np.concatenate(ys)


def summaries(paths):
    return [
        {"path": str(Path(p).resolve().relative_to(ROOT))
         if Path(p).resolve().is_relative_to(ROOT) else str(p),
         **json.loads(Path(p).with_suffix(".json").read_text())}
        for p in paths
    ]


def metrics(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {
        "log_loss": float(log_loss(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "auc": float(roc_auc_score(y, p)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", nargs="+", default=[
        str(DATA / f"train_{level}.npz") for level in LEVELS])
    parser.add_argument("--validation", nargs="+", default=[
        str(DATA / f"validation_{level}.npz") for level in LEVELS])
    parser.add_argument("--out", default=str(MODELS / "guess_model"))
    args = parser.parse_args()

    x_train, y_train = load(args.train)
    x_val, y_val = load(args.validation)
    print(f"train {len(y_train)} rows (won {y_train.mean():.1%}), "
          f"validation {len(y_val)} rows (won {y_val.mean():.1%})")

    start = time.time()
    model = HistGradientBoostingClassifier(**PARAMS)
    model.fit(x_train, y_train)
    print(f"trained {model.n_iter_} iterations in {time.time() - start:.0f}s")

    # Reference points on the validation set:
    #   constant  - always predict the training win rate;
    #   p_only    - logistic regression on the cell's mine probability
    #               and the game's progress (no board shape at all).
    simple = ["p_mine", "opened_fraction", "mines_left", "unknown_cells"]
    columns = [FEATURE_NAMES.index(name) for name in simple]
    reference = LogisticRegression(max_iter=1000)
    reference.fit(x_train[:, columns], y_train)

    results = {
        "constant": metrics(y_val, np.full(len(y_val), y_train.mean())),
        "logistic_simple": metrics(
            y_val, reference.predict_proba(x_val[:, columns])[:, 1]
        ),
        "model": metrics(y_val, model.predict_proba(x_val)[:, 1]),
    }

    for name, m in results.items():
        print(f"  {name:16s} log-loss {m['log_loss']:.4f}  "
              f"Brier {m['brier']:.4f}  AUC {m['auc']:.4f}")

    # Permutation importance on a fixed validation subsample.
    rng = np.random.default_rng(RANDOM_STATE)
    sample = rng.choice(len(y_val), size=min(20_000, len(y_val)),
                        replace=False)
    importance = permutation_importance(
        model, x_val[sample], y_val[sample], scoring="neg_log_loss",
        n_repeats=3, random_state=RANDOM_STATE,
    )
    ranked = sorted(zip(FEATURE_NAMES, importance.importances_mean),
                    key=lambda kv: -kv[1])
    print("top features (log-loss increase when shuffled):")
    for name, value in ranked[:10]:
        print(f"  {name:20s} {value:.5f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out.with_suffix(".joblib"))

    meta = {
        "model": "HistGradientBoostingClassifier",
        "target": "game won, given the guessed cell was safe",
        "params": PARAMS,
        "iterations": int(model.n_iter_),
        "sklearn_version": sklearn.__version__,
        "train_data": {
            "files": summaries(args.train),
            "rows_used": int(len(y_train)),
        },
        "validation_data": {
            "files": summaries(args.validation),
            "rows_used": int(len(y_val)),
        },
        "validation_metrics": results,
        "permutation_importance": {k: float(v) for k, v in ranked},
        "feature_names": FEATURE_NAMES,
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"saved {out.with_suffix('.joblib')}")


if __name__ == "__main__":
    main()
