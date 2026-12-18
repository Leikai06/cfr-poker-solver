"""Tests for the checker that compares a strategy with the known Kuhn solution."""

import pytest

from pokerbot.eval.kuhn_equilibrium import (
    KUHN_GAME_VALUE,
    check_kuhn_equilibrium,
    kuhn_equilibrium_strategy,
    kuhn_key_rates,
)


def test_game_value_constant():
    assert KUHN_GAME_VALUE == pytest.approx(-1 / 18)


@pytest.mark.parametrize("alpha", [0.0, 0.1, 0.2, 1 / 3])
def test_exact_equilibria_pass(alpha):
    assert check_kuhn_equilibrium(kuhn_equilibrium_strategy(alpha)) == []


def test_strategy_has_all_keys_and_sums_to_one():
    strategy = kuhn_equilibrium_strategy(0.1)
    assert len(strategy) == 12
    for probs in strategy.values():
        assert probs["p"] + probs["b"] == pytest.approx(1.0)


def test_alpha_too_large_fails():
    messages = check_kuhn_equilibrium(kuhn_equilibrium_strategy(0.5))
    assert messages
    assert any("alpha" in m for m in messages)


def test_wrong_infoset_reported():
    strategy = kuhn_equilibrium_strategy(0.1)
    strategy["Kb"] = {"p": 0.5, "b": 0.5}
    messages = check_kuhn_equilibrium(strategy)
    assert len(messages) == 1
    assert "Kb" in messages[0]


def test_missing_infoset_reported():
    strategy = kuhn_equilibrium_strategy(0.1)
    del strategy["Qp"]
    messages = check_kuhn_equilibrium(strategy)
    assert len(messages) == 1
    assert "Qp" in messages[0]


def test_key_rates():
    assert kuhn_key_rates(kuhn_equilibrium_strategy(0.1)) == pytest.approx((0.1, 0.3))
