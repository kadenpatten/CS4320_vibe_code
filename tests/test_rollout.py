import random
from collections import Counter

import pytest

from observation.cells import UNKNOWN
from game.classic_bot import ClassicBot
from game.simulator import ClassicSimulator
from ml.policies import RolloutPolicy
from ml.sampling import sample_layout
from solver import Move, analyze_counted
from tests.test_classic import make_state
from tests.test_counting import brute_force


def partial_game(seed, width=6, height=6, mines=7, clicks=3):
    """A simulator game after a few safe clicks."""

    rng = random.Random(seed)
    sim = ClassicSimulator.custom(width, height, mines, seed=seed)
    sim.reveal((rng.randrange(width), rng.randrange(height)))

    for _ in range(clicks):
        safe = [c for c, v in sim.values.items()
                if v == UNKNOWN and c not in sim.mines]
        if sim.over or not safe:
            break
        sim.reveal(rng.choice(safe))

    return sim


@pytest.mark.parametrize("seed", range(5))
def test_layouts_follow_the_exact_probabilities(seed):
    """Sampled mine frequencies match the exact marginals."""

    state = make_state([".1.1...", "......."], total_mines=3)
    expected = brute_force(state.board, 3)
    rng = random.Random(seed)
    n = 3000
    counts = Counter()

    for _ in range(n):
        layout = sample_layout(state, rng)
        assert len(layout) == 3
        counts.update(layout)

    for cell, p in expected.items():
        assert counts[cell] / n == pytest.approx(p, abs=0.04), cell


@pytest.mark.parametrize("seed", range(20))
def test_layouts_are_consistent_with_the_numbers(seed):
    sim = partial_game(seed)
    state = sim.read()

    if state.over:
        pytest.skip("game ended")

    layout = sample_layout(state, random.Random(seed))
    replay = ClassicSimulator.from_layout(state, layout)

    assert len(layout) == state.total_mines
    for cell, value in sim.values.items():
        if value >= 0:
            assert replay.numbers[cell] == value, cell
            assert cell not in layout


def test_exclude_keeps_a_cell_safe():
    state = make_state(["...."] * 3, total_mines=11)   # 12 cells, 11 mines
    layout = sample_layout(state, random.Random(0), exclude=(1, 1))

    assert (1, 1) not in layout and len(layout) == 11


def test_clone_is_independent():
    sim = partial_game(1)
    copy = sim.clone()
    cell = next(c for c, v in sim.values.items()
                if v == UNKNOWN and c not in sim.mines)
    copy.reveal(cell)

    assert sim.values[cell] == UNKNOWN
    assert copy.values[cell] != UNKNOWN


def test_rollout_picks_an_uncertain_unopened_cell():
    """
    One row ". 1 . 1 . . ." with 2 mines: nothing is certain, so the
    rollout policy must compare candidates and pick an unopened one.
    """

    sim = ClassicSimulator.custom(7, 1, 2, seed=0)
    sim.new_game(mines={(2, 0), (6, 0)})
    sim.reveal((1, 0))
    sim.reveal((3, 0))
    state = sim.read()
    analysis = analyze_counted(state.board, 2)
    policy = RolloutPolicy(samples=20, top_k=4, rng=random.Random(0))
    default = Move((0, 0), analysis.probability((0, 0)))

    move = policy.choose(state, analysis, default)

    assert state.cell(move.cell) == UNKNOWN
    assert 0.0 < move.probability < 1.0


def test_bot_plays_with_rollout_policy():
    sim = ClassicSimulator(seed=2)
    sim.set_level("beginner")
    policy = RolloutPolicy(samples=3, top_k=3, rng=random.Random(2))
    bot = ClassicBot(sim, verbose=False, policy=policy)
    results = [bot.play_game() for _ in range(3)]

    assert all(r.won or r.lost_on_guess for r in results)
