"""Step 2: regret matching and the average strategy.

Run just these tests with:
    .venv/bin/pytest tests/test_step2_infoset.py -v
"""

import pytest

from pokerbot.cfr.infoset import InfoSetNode


def node_with_regrets(regrets):
    node = InfoSetNode(list(regrets))
    node.regret_sum = dict(regrets)
    return node


def test_fresh_node_plays_uniform():
    assert InfoSetNode(["p", "b"]).current_strategy() == pytest.approx({"p": 0.5, "b": 0.5})


def test_positive_regrets_normalized():
    node = node_with_regrets({"p": 1.0, "b": 3.0})
    assert node.current_strategy() == pytest.approx({"p": 0.25, "b": 0.75})


def test_negative_regrets_clipped():
    node = node_with_regrets({"p": -2.0, "b": 4.0})
    assert node.current_strategy() == pytest.approx({"p": 0.0, "b": 1.0})


def test_all_nonpositive_is_uniform():
    node = node_with_regrets({"p": -1.0, "b": 0.0})
    assert node.current_strategy() == pytest.approx({"p": 0.5, "b": 0.5})


def test_three_actions():
    node = node_with_regrets({"f": 0.0, "c": 2.0, "r": 2.0})
    assert node.current_strategy() == pytest.approx({"f": 0.0, "c": 0.5, "r": 0.5})


def test_accumulate_and_average():
    node = InfoSetNode(["p", "b"])
    node.accumulate_strategy({"p": 0.5, "b": 0.5}, 1.0)
    node.accumulate_strategy({"p": 0.0, "b": 1.0}, 2.0)
    assert node.strategy_sum == pytest.approx({"p": 0.5, "b": 2.5})
    assert node.average_strategy() == pytest.approx({"p": 1 / 6, "b": 5 / 6})


def test_average_with_no_data_is_uniform():
    assert InfoSetNode(["p", "b"]).average_strategy() == pytest.approx({"p": 0.5, "b": 0.5})


def test_current_strategy_is_a_copy():
    node = node_with_regrets({"p": 1.0, "b": 3.0})
    node.current_strategy()["p"] = 99.0
    assert node.regret_sum == {"p": 1.0, "b": 3.0}
    assert node.current_strategy() == pytest.approx({"p": 0.25, "b": 0.75})


def test_average_strategy_is_a_copy():
    node = InfoSetNode(["p", "b"])
    node.accumulate_strategy({"p": 0.5, "b": 0.5}, 1.0)
    node.average_strategy()["p"] = 99.0
    assert node.strategy_sum == pytest.approx({"p": 0.5, "b": 0.5})
