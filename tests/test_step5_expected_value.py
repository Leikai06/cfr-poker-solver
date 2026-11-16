"""Step 5: the expected value of a strategy.

Run just these tests with:
    .venv/bin/pytest tests/test_step5_expected_value.py -v
"""

import pytest

from tests.kuhn_strategies import ALL_KEYS, always_bet, uniform
from pokerbot.eval.expected_value import expected_value
from pokerbot.eval.kuhn_equilibrium import KUHN_GAME_VALUE, kuhn_equilibrium_strategy
from pokerbot.games.kuhn import KuhnPoker

game = KuhnPoker()


@pytest.mark.parametrize("alpha", [0.0, 0.1, 1 / 3])
def test_equilibrium_value(alpha):
    assert expected_value(game, kuhn_equilibrium_strategy(alpha)) == pytest.approx(KUHN_GAME_VALUE)


def test_default_player_is_zero():
    strategy = kuhn_equilibrium_strategy(0.1)
    assert expected_value(game, strategy) == pytest.approx(expected_value(game, strategy, 0))


def test_zero_sum():
    assert expected_value(game, uniform(), 0) == pytest.approx(-expected_value(game, uniform(), 1))


def test_missing_keys_are_uniform():
    explicit = {key: {"p": 0.5, "b": 0.5} for key in ALL_KEYS}
    assert expected_value(game, uniform()) == pytest.approx(expected_value(game, explicit))


def test_always_bet_vs_always_call():
    # Every hand goes bet-call to showdown; player 0 has the higher card half the time.
    assert expected_value(game, always_bet()) == pytest.approx(0.0)


def test_always_check():
    # Every hand is check-check: +1 or -1, equally often.
    never_bet = {key: {"p": 1.0, "b": 0.0} for key in ALL_KEYS}
    assert expected_value(game, never_bet) == pytest.approx(0.0)
