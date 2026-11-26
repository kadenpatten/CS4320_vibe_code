import pytest

from observation.cells import UNKNOWN, MINE
from game.classic_bot import ClassicBot
from game.simulator import ClassicSimulator
from simulate import wilson_interval


def simulator(level="beginner", seed=0, mines=None):
    sim = ClassicSimulator(seed=seed)
    sim.set_level(level)
    if mines is not None:
        sim.new_game(mines=mines)
    return sim


@pytest.mark.parametrize("seed", range(50))
def test_first_click_is_safe_and_mine_count_is_exact(seed):
    sim = simulator("expert", seed)
    sim.reveal((0, 0))

    assert not sim.lost
    assert len(sim.mines) == 99
    assert (0, 0) not in sim.mines


def test_flood_fill_opens_zeros_and_their_border():
    # A single mine at (4, 4) on the 9x9 beginner board.
    sim = simulator(mines={(4, 4)})
    sim.reveal((0, 0))
    state = sim.read()

    # Everything except the mine opens (the board is one connected
    # zero region bordered by the 8 numbers around the mine).
    assert sim.won
    assert state.cell((4, 4)) == UNKNOWN
    assert state.cell((3, 3)) == 1
    assert state.cell((0, 0)) == 0
    assert state.face == "glasses"


def test_number_cell_does_not_flood():
    sim = simulator(mines={(1, 0)})
    sim.reveal((0, 0))
    state = sim.read()

    assert state.cell((0, 0)) == 1
    assert state.count(UNKNOWN) == 80


def test_hitting_a_mine_loses_and_freezes_the_board():
    sim = simulator(mines={(1, 0), (8, 8)})
    sim.reveal((0, 0))
    sim.reveal((1, 0))
    state = sim.read()

    assert state.lost and state.over and state.face == "sad"
    assert state.cell((1, 0)) == MINE

    sim.reveal((5, 5))            # ignored after the game ends
    assert sim.read().count(UNKNOWN) == state.count(UNKNOWN)


def test_reveal_off_board_raises():
    with pytest.raises(ValueError):
        simulator().reveal((9, 0))


def test_same_seed_same_game():
    a, b = simulator("expert", 3), simulator("expert", 3)
    a.reveal((5, 5))
    b.reveal((5, 5))

    assert a.mines == b.mines


def test_bot_finishes_games_in_the_simulator():
    """The bot plays the simulator through the ClassicBrowser interface."""

    sim = simulator("beginner", seed=1)
    bot = ClassicBot(sim, verbose=False)
    results = [bot.play_game() for _ in range(30)]

    assert all(r.won or r.guesses > 0 for r in results)   # losses need a guess
    assert any(r.won for r in results)
    assert all(r.won == (r.opened_fraction == 1.0) for r in results)


def test_wilson_interval():
    low, high = wilson_interval(40, 100)
    assert low < 0.4 < high
    assert high - low == pytest.approx(0.19, abs=0.01)
