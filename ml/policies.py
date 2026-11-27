"""
Guess policies: what ClassicBot clicks when nothing is certain.

* SolverPolicy  - the baseline: the solver's lowest-probability cell.
* ExplorePolicy - the baseline, but with probability `epsilon` a random
                  candidate instead; records the features of every
                  chosen cell (training data).
* ModelPolicy   - picks the candidate maximizing
                  P(safe) * P(win | safe), the second factor from a
                  trained classifier.
* RolloutPolicy - a reference, not a learned policy: samples mine
                  layouts consistent with the board, plays each top
                  candidate out with the solver policy on every sample,
                  and picks the one that won most often. Slow; it
                  measures how much better guessing could do.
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


class RolloutPolicy:
    name = "rollout"

    def __init__(self, samples=10, top_k=5, rng=None):
        """
        Args:
            samples: sampled layouts per decision; every candidate is
                played out on each one (paired comparison).
            top_k: candidates considered, lowest P(mine) first.
        """

        self.samples = samples
        self.top_k = top_k
        self.rng = rng or random.Random(0)

    def _options(self, state, analysis, default):
        options = candidates(state, analysis)[:self.top_k]

        if default.cell not in options:
            options = options[:self.top_k - 1] + [default.cell]

        return sorted(options, key=lambda c: (analysis.probability(c), c))

    def _play_out(self, simulator, cell):
        """1 if revealing `cell` and then following the solver wins."""

        # Imported here: game.classic_bot imports nothing from ml.
        from game.classic_bot import ClassicBot

        simulator.reveal(cell)

        if simulator.lost:
            return 0

        return int(ClassicBot(simulator, verbose=False).play_current().won)

    def outcomes(self, state, analysis, options):
        """
        (samples, len(options)) array of 0/1: did revealing option j on
        sampled layout i, then following the solver, win? Every option
        is played on the same layouts, except on the first click (see
        below).
        """

        from game.simulator import ClassicSimulator
        from ml.sampling import sample_layout

        result = np.zeros((self.samples, len(options)), np.int8)

        for s in range(self.samples):
            if not state.started:
                # First click: the game guarantees it is safe, so each
                # candidate gets its own layout that spares it.
                for i, cell in enumerate(options):
                    layout = sample_layout(state, self.rng, exclude=cell)
                    sim = ClassicSimulator.from_layout(state, layout)
                    result[s, i] = self._play_out(sim, cell)
            else:
                layout = sample_layout(state, self.rng)
                base = ClassicSimulator.from_layout(state, layout)

                for i, cell in enumerate(options):
                    result[s, i] = self._play_out(base.clone(), cell)

        return result

    def win_counts(self, state, analysis, options):
        return self.outcomes(state, analysis, options).sum(axis=0).tolist()

    def choose(self, state, analysis, default):
        options = self._options(state, analysis, default)

        if len(options) == 1:
            return default

        wins = self.win_counts(state, analysis, options)
        # Ties go to the lower P(mine): options are sorted by it.
        best = max(range(len(options)), key=lambda i: (wins[i], -i))
        cell = options[best]

        return Move(cell, analysis.probability(cell))


class RolloutRecorder(RolloutPolicy):
    """
    Plays exactly like the solver, but at every guess also measures
    each top candidate by rollouts and records the result (the solver's
    decisions with counterfactual values for the alternatives).
    """

    name = "rollout-recorder"

    def start_game(self):
        self.decisions = []

    def choose(self, state, analysis, default):
        options = self._options(state, analysis, default)

        if len(options) > 1:
            self.decisions.append({
                "x": features(state, analysis, options),
                "outcomes": self.outcomes(state, analysis, options),
                "solver_index": options.index(default.cell),
                "first_click": not state.started,
            })

        return default
