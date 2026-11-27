"""
Analysis of rollout data: how much better than the solver could
guessing be?

Each recorded decision has, for every top candidate, the 0/1 outcomes
of S paired rollouts (same sampled layouts for every candidate). The
best candidate is picked on one half of the samples and scored on the
other half (and vice versa), so the estimate isn't inflated by picking
whichever candidate got lucky.
"""

import numpy as np


def decisions(data):
    """Split the per-candidate rows of a rollout file into decisions."""

    ids = data["decision"]
    bounds = np.flatnonzero(np.diff(ids)) + 1
    starts = np.concatenate([[0], bounds])
    ends = np.concatenate([bounds, [len(ids)]])

    return [slice(a, b) for a, b in zip(starts, ends)]


def split_half_gains(outcomes, solver_index):
    """
    Estimated win-probability gain of choosing by rollouts instead of
    taking the solver's choice, at one decision.

    Args:
        outcomes: (samples, candidates) 0/1 array.
        solver_index: column of the solver's choice.
    """

    half = outcomes.shape[0] // 2
    gains = []

    for pick, score in ((slice(0, half), slice(half, None)),
                        (slice(half, None), slice(0, half))):
        means = outcomes[pick].mean(axis=0)
        # Ties go to the solver's choice, then to lower P(mine) (order).
        best = solver_index
        for j in range(len(means)):
            if means[j] > means[best]:
                best = j
        values = outcomes[score].mean(axis=0)
        gains.append(values[best] - values[solver_index])

    return float(np.mean(gains))


def headroom(data, guesses_per_game):
    """Summary of the possible gain over the solver."""

    gains, oracle, solver_best = [], [], 0

    for d in decisions(data):
        outcomes = data["outcomes"][d].T      # (samples, candidates)
        solver = int(np.flatnonzero(data["is_solver"][d])[0])
        gains.append(split_half_gains(outcomes, solver))
        values = outcomes.mean(axis=0)
        oracle.append(values.max() - values[solver])
        solver_best += values[solver] >= values.max()

    gains = np.array(gains)
    se = gains.std(ddof=1) / np.sqrt(len(gains))

    return {
        "decisions": len(gains),
        "gain_per_decision": float(gains.mean()),
        "gain_per_decision_ci95": [float(gains.mean() - 1.96 * se),
                                   float(gains.mean() + 1.96 * se)],
        "guesses_per_game": guesses_per_game,
        "gain_per_game": float(gains.mean() * guesses_per_game),
        "gain_per_game_ci95": [
            float((gains.mean() - 1.96 * se) * guesses_per_game),
            float((gains.mean() + 1.96 * se) * guesses_per_game),
        ],
        "oracle_gain_per_decision_upper_bound": float(np.mean(oracle)),
        "solver_choice_already_best": solver_best / len(gains),
    }
