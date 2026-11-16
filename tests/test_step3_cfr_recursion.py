"""Step 3: one pass of the CFR recursion.

Run just these tests with:
    .venv/bin/pytest tests/test_step3_cfr_recursion.py -v

Each test runs a single `cfr` pass from a brand-new trainer, so every
information set starts out playing 50/50.
"""

import pytest

from pokerbot.cfr.trainer import CFRTrainer
from pokerbot.games.kuhn import KuhnPoker

ALL_KEYS = {"J", "Q", "K", "Jp", "Qp", "Kp", "Jb", "Qb", "Kb", "Jpb", "Qpb", "Kpb"}


@pytest.fixture
def trainer():
    t = CFRTrainer(KuhnPoker())
    t.root_value = t.cfr(t.game.initial_state(), (1.0, 1.0), 1.0)
    return t


def test_root_value_is_zero_sum(trainer):
    v0, v1 = trainer.root_value
    assert v0 == pytest.approx(-v1)


def test_creates_all_twelve_infosets(trainer):
    assert set(trainer.nodes) == ALL_KEYS


def test_regrets_king_facing_bet(trainer):
    # Player 1 holds K and faces a bet in 2 of the 6 deals. Each deal: chance
    # 1/6 x player 0 bet probability 1/2 = 1/12. Folding loses 1, calling wins
    # 2, playing 50/50 is worth 0.5, so the regrets are 2 x 1/12 x (-1.5 or +1.5).
    assert trainer.nodes["Kb"].regret_sum == pytest.approx({"p": -0.25, "b": 0.25})


def test_strategy_frozen_within_iteration(trainer):
    # "J" is visited twice in one pass (deals J-Q and J-K). Both visits must use
    # the strategy from the START of the iteration (50/50), even though the
    # first visit already updated J's regrets.
    assert trainer.nodes["J"].strategy_sum == pytest.approx({"p": 1.0, "b": 1.0})


def test_get_node_reuses_existing():
    t = CFRTrainer(KuhnPoker())
    assert t.get_node("J", ["p", "b"]) is t.get_node("J", ["p", "b"])


def test_get_node_creates_with_actions():
    t = CFRTrainer(KuhnPoker())
    node = t.get_node("Qb", ["p", "b"])
    assert node.actions == ["p", "b"]
    assert t.nodes["Qb"] is node


def test_strategy_sum_weighted_by_own_reach(trainer):
    # "Kpb": player 0 holds K, passed (50%), then faced a bet. Player 0's own
    # reach is 0.5 (player 1's bet and the deal don't count). Two deals reach it,
    # each adding 0.5 x 0.5 per action.
    assert trainer.nodes["Kpb"].strategy_sum == pytest.approx({"p": 0.5, "b": 0.5})
