"""
Guess policies: what ClassicBot clicks when nothing is certain.

* SolverPolicy  - the baseline: the solver's lowest-probability cell.
* ExplorePolicy - the baseline, but with probability `epsilon` a random
                  candidate instead; records the features of every
                  chosen cell (training data).
* ModelPolicy   - picks the candidate maximizing
                  P(safe) * P(win | safe), the second factor from a
                  trained classifier.
"""

import random

import numpy as np

from ml.features import candidates, features
from solver import Move


class SolverPolicy:
    name = "solver"

    def choose(self, state, analysis, default):
        return default


class ExplorePolicy:
    name = "explore"

    def __init__(self, epsilon=0.25, rng=None):
        self.epsilon = epsilon
        self.rng = rng or random.Random(0)
        self.rows = []   # (features, explored, decision index), this game

    def start_game(self):
        self.rows = []

    def choose(self, state, analysis, default):
        options = candidates(state, analysis)

        if default.cell not in options:
            options.append(default.cell)

        explored = self.rng.random() < self.epsilon
        cell = self.rng.choice(options) if explored else default.cell

        x = features(state, analysis, [cell], all_candidates=options)[0]
        self.rows.append((x, explored, len(self.rows)))

        return Move(cell, analysis.probability(cell))


class ModelPolicy:
    name = "model"

    def __init__(self, model):
        """`model`: a fitted classifier with predict_proba, giving P(win | safe)."""

        self.model = model

    def scores(self, state, analysis, options):
        x = features(state, analysis, options)
        p_safe = 1.0 - x[:, 0]   # feature 0 is p_mine
        p_win = self.model.predict_proba(x)[:, 1]
        return p_safe * p_win

    def choose(self, state, analysis, default):
        options = candidates(state, analysis)

        if default.cell not in options:
            options.append(default.cell)

        if len(options) == 1:
            return default

        best = int(np.argmax(self.scores(state, analysis, options)))
        cell = options[best]

        return Move(cell, analysis.probability(cell))
