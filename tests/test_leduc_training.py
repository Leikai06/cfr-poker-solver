"""Does CFR find the right answer on Leduc poker?

There is no known strategy table to compare with, as there was for Kuhn. These
tests check what can be checked: the strategy gets hard to beat, its value is
close to the known one, and the known value is inside the guaranteed range.

Run just these tests with:
    .venv/bin/pytest tests/test_leduc_training.py -v

One training run is shared by all of them, and takes a few seconds.
"""

from types import SimpleNamespace

import pytest

from pokerbot.cfr.trainer import CFRTrainer
from pokerbot.eval.expected_value import expected_value
from pokerbot.eval.exploitability import best_response_value, exploitability
from pokerbot.games.leduc import LeducPoker
from pokerbot.train_leduc import LEDUC_GAME_VALUE, guaranteed_range

ITERATIONS = 500
EARLY = 50


@pytest.fixture(scope="module")
def trained():
    """The result of one training run, with the exploitability it had early on."""
    game = LeducPoker()
    trainer = CFRTrainer(game)
    trainer.train(EARLY)
    early_exploitability = exploitability(game, trainer.average_strategy())
    trainer.train(ITERATIONS - EARLY)  # carries on from where it stopped
    strategy = trainer.average_strategy()
    return SimpleNamespace(
        game=game,
        strategy=strategy,
        early_exploitability=early_exploitability,
        exploitability=exploitability(game, strategy),
    )


@pytest.mark.parametrize("player, expected", [(0, 167 / 80), (1, 383 / 144)])
def test_best_response_to_uniform_play_is_exact(player, expected):
    """Leduc is the first game here with a deal in the middle of a hand.

    The best responder has to count how likely each public card is. Kuhn has no
    public card, so its tests can't notice if that is left out. An empty
    strategy plays uniformly everywhere, and two separate implementations
    agree on these exact values.
    """
    assert best_response_value(LeducPoker(), {}, player) == pytest.approx(expected, abs=1e-9)


def test_finds_every_information_set(trained):
    assert len(trained.strategy) == 288


def test_every_average_strategy_is_a_probability_distribution(trained):
    for key, probabilities in trained.strategy.items():
        assert sum(probabilities.values()) == pytest.approx(1.0), key
        assert all(p >= 0 for p in probabilities.values()), key


def test_exploitability_falls(trained):
    assert trained.exploitability < trained.early_exploitability  # observed: 0.281 early
    assert trained.exploitability < 0.14  # observed: 0.0558


def test_game_value_is_close_to_the_known_value(trained):
    """By itself this doesn't show learning: playing uniformly everywhere is
    already only about 0.0075 away (its value is -0.078125). The exploitability
    test above is the one that shows learning.
    """
    value = expected_value(trained.game, trained.strategy)
    assert value == pytest.approx(LEDUC_GAME_VALUE, abs=0.0105)  # observed: 0.0042 away


def test_guaranteed_range_contains_the_known_value(trained):
    low, high = guaranteed_range(trained.game, trained.strategy)  # observed: -0.150 to -0.039
    assert low <= LEDUC_GAME_VALUE <= high
    assert high - low == pytest.approx(2 * trained.exploitability)


def test_guaranteed_range_holds_for_an_untrained_strategy():
    """The guarantee needs no training. An empty strategy plays uniformly everywhere."""
    low, high = guaranteed_range(LeducPoker(), {})
    assert low <= LEDUC_GAME_VALUE <= high
