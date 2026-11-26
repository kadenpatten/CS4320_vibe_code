import random

import numpy as np
import pytest

from game.classic_bot import ClassicBot
from game.simulator import ClassicSimulator
from generate_data import generate
from ml.features import FEATURE_NAMES, N_FEATURES, candidates, features
from ml.policies import ExplorePolicy, ModelPolicy
from solver import Move, analyze_counted
from tests.test_classic import make_state


def column(name):
    return FEATURE_NAMES.index(name)


class ConstantModel:
    """Predicts the same P(win) for every candidate."""

    def predict_proba(self, x):
        return np.tile([0.5, 0.5], (len(x), 1))


def test_feature_names_match_width():
    state = make_state(["...."] * 4, total_mines=4)
    analysis = analyze_counted(state.board, 4)

    assert features(state, analysis, [(0, 0)]).shape == (1, N_FEATURES)
    assert len(set(FEATURE_NAMES)) == N_FEATURES


def test_fresh_board_candidates_are_one_per_kind():
    state = make_state(["....."] * 5, total_mines=5)
    analysis = analyze_counted(state.board, 5)
    cells = candidates(state, analysis)

    # Corner, edge, one step in, and the center.
    assert cells == [(0, 0), (0, 1), (1, 1), (2, 2)]
    assert all(analysis.probability(c) == pytest.approx(0.2) for c in cells)


def test_cell_features():
    state = make_state([
        ".1..",
        "11..",
        "....",
    ], total_mines=2)
    analysis = analyze_counted(state.board, 2)
    x = features(state, analysis, [(0, 0), (3, 2)])

    corner, far = x
    assert corner[column("p_mine")] == pytest.approx(1.0)
    assert corner[column("walls")] == 5
    assert corner[column("number_neighbors")] == 3
    assert corner[column("is_frontier")] == 1
    assert far[column("is_frontier")] == 0
    assert far[column("unknown_neighbors")] == 3
    # The patch sees the board edge as walls.
    assert corner[column("patch_-1_-1")] == -2
    assert corner[column("patch_1_0")] == 1


def test_certain_mines_are_never_candidates():
    state = make_state([
        ".1..",
        "11..",
        "....",
    ], total_mines=2)
    analysis = analyze_counted(state.board, 2)

    assert (0, 0) not in candidates(state, analysis)


@pytest.mark.parametrize("epsilon", [0.0, 1.0])
def test_explore_policy_records_one_row_per_guess(epsilon):
    state = make_state(["....."] * 5, total_mines=5)
    analysis = analyze_counted(state.board, 5)
    policy = ExplorePolicy(epsilon, random.Random(1))
    default = Move((2, 2), 0.2)

    move = policy.choose(state, analysis, default)

    if epsilon == 0.0:
        assert move == default
    else:
        assert move.cell in candidates(state, analysis) + [default.cell]

    assert len(policy.rows) == 1
    assert policy.rows[0][0].shape == (N_FEATURES,)
    assert policy.rows[0][1] == (epsilon == 1.0)


def test_model_policy_prefers_safer_cells_when_value_is_equal():
    """With a constant P(win | safe), the score is P(safe): lowest P(mine) wins."""

    # The 1 touches five unknown cells (one mine among them); the other
    # two mines are in the eight interior cells.
    state = make_state([".1.....", "......."], total_mines=3)
    analysis = analyze_counted(state.board, 3)
    policy = ModelPolicy(ConstantModel())
    default = Move((0, 0), analysis.probability((0, 0)))

    move = policy.choose(state, analysis, default)
    lowest = min(analysis.probability(c)
                 for c in candidates(state, analysis) + [default.cell])

    assert move.probability == pytest.approx(lowest)
    assert analysis.probability((0, 0)) == pytest.approx(0.2)
    assert analysis.density == pytest.approx(0.25)


def test_bot_plays_with_model_policy():
    sim = ClassicSimulator(seed=4)
    sim.set_level("beginner")
    bot = ClassicBot(sim, verbose=False, policy=ModelPolicy(ConstantModel()))
    results = [bot.play_game() for _ in range(10)]

    assert all(r.guesses >= 1 for r in results)   # the first click is a guess
    assert all(r.won or r.lost_on_guess for r in results)


def test_load_model_checks_feature_names(tmp_path):
    import json
    import joblib
    from ml.model_io import IncompatibleModel, load_model

    path = tmp_path / "m.joblib"
    joblib.dump({"stand-in": "model"}, path)

    with pytest.raises(IncompatibleModel):          # no metadata
        load_model(path)

    meta = tmp_path / "m.json"
    meta.write_text(json.dumps({"feature_names": FEATURE_NAMES[:-1]}))
    with pytest.raises(IncompatibleModel):          # different features
        load_model(path)

    meta.write_text(json.dumps({"feature_names": FEATURE_NAMES}))
    assert load_model(path) == {"stand-in": "model"}


def test_generated_data_does_not_depend_on_workers(tmp_path):
    a = generate("beginner", "validation", 30, 0.5, 1, tmp_path / "a.npz",
                 verbose=False)
    b = generate("beginner", "validation", 30, 0.5, 2, tmp_path / "b.npz",
                 verbose=False)
    a, b = np.load(a), np.load(b)

    for key in a.files:
        assert np.array_equal(a[key], b[key],
                              equal_nan=a[key].dtype.kind == "f"), key
    assert len(a["safe"]) > 0
