"""
Load a trained guess model, refusing one made with different features.

train.py writes <name>.joblib (the model) and <name>.json (metadata,
including the feature names in order). If ml/features.py has changed
since, the model would silently get features it wasn't trained on, so
loading checks the names first.
"""

import json
from pathlib import Path

import joblib

from ml.features import FEATURE_NAMES


class IncompatibleModel(ValueError):
    """The model was trained with a different feature set."""


def load_model(path):
    path = Path(path)
    meta_path = path.with_suffix(".json")

    if not meta_path.exists():
        raise IncompatibleModel(
            f"{meta_path} is missing; can't check the model's features"
        )

    names = json.loads(meta_path.read_text()).get("feature_names")

    if names != FEATURE_NAMES:
        raise IncompatibleModel(
            f"{path} was trained with different features than "
            "ml/features.py now computes; retrain it with train.py"
        )

    return joblib.load(path)
