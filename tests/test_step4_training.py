"""Step 4: the training loop and the average strategy.

Run just these tests with:
    .venv/bin/pytest tests/test_step4_training.py -v

To watch a full training run:  .venv/bin/python -m pokerbot.train_kuhn
"""

import pytest

from pokerbot.cfr.trainer import CFRTrainer
from pokerbot.games.kuhn import KuhnPoker

KUHN_GAME_VALUE = -1 / 18


def make_trainer():
    return CFRTrainer(KuhnPoker())


def test_train_iteration_returns_pair():
    v0, v1 = make_trainer().train_iteration()
    assert v0 == pytest.approx(-v1)


def test_train_iteration_resets_frozen_strategies():
    t = make_trainer()
    t.train_iteration()
    t.train_iteration()
    # On the second pass, "J" must use its updated strategy, not the stale
    # one from the first pass, so its strategy_sum is no longer exactly 50/50.
    assert t.nodes["J"].strategy_sum["p"] != pytest.approx(t.nodes["J"].strategy_sum["b"])


def test_both_players_update_in_the_same_pass():
    """The exact regrets after one iteration, worked out by hand.

    Everyone plays 50/50 during the first iteration. If the players took turns
    instead, the second one would face a strategy the first had already
    changed, or wouldn't be updated at all, and these numbers would differ.

    Example, "Jp": player 1 holds J and player 0 passed. Against either card,
    passing is worth -1 and betting is worth -0.5 (player 0 folds half the time
    and calls half the time: +1 or -2). Playing 50/50 is worth -0.75, so
    betting has a regret of +0.25. Two deals each bring the game here with
    probability 1/6 x 1/2 = 1/12, so the total is 2 x 1/12 x 0.25 = 1/24.
    """
    t = make_trainer()
    t.train_iteration()
    bet_regrets = {
        # Player 0: the first decision, then facing a bet
        "J": 1 / 8, "Q": 1 / 8, "K": 1 / 8,
        "Jpb": -1 / 12, "Qpb": 1 / 12, "Kpb": 1 / 4,
        # Player 1: after a pass, then after a bet
        "Jp": 1 / 24, "Qp": 1 / 24, "Kp": 1 / 24,
        "Jb": -1 / 12, "Qb": 1 / 12, "Kb": 1 / 4,
    }
    assert set(t.nodes) == set(bet_regrets)
    for key, bet in bet_regrets.items():
        # At 50/50 the two regrets are always opposites.
        assert t.nodes[key].regret_sum == pytest.approx({"p": -bet, "b": bet}), key


def test_iterations_done_counts_across_train_calls():
    t = make_trainer()
    assert t.iterations_done == 0
    seen = []
    t.train(3, lambda iteration, value: seen.append((iteration, t.iterations_done)))
    t.train(2, lambda iteration, value: seen.append((iteration, t.iterations_done)))
    # train's own count starts again at 1, but iterations_done carries on.
    assert seen == [(1, 1), (2, 2), (3, 3), (1, 4), (2, 5)]


def test_iterations_done_is_t_while_iteration_t_runs():
    during = []

    class RecordingTrainer(CFRTrainer):
        def cfr(self, state, reach, chance_reach):
            if self.game.is_chance_node(state):  # once per pass: the deal
                during.append(self.iterations_done)
            return super().cfr(state, reach, chance_reach)

    RecordingTrainer(KuhnPoker()).train(3)
    assert during == [1, 2, 3]


def test_train_calls_callback_every_n():
    seen = []
    make_trainer().train(10, lambda t, value: seen.append(t), every=5)
    assert seen == [5, 10]


def test_train_calls_callback_on_final_iteration():
    seen = []
    make_trainer().train(7, lambda t, value: seen.append(t), every=5)
    assert seen == [5, 7]
    seen.clear()
    make_trainer().train(3, lambda t, value: seen.append(t), every=10)
    assert seen == [3]


def test_train_without_callback():
    value = make_trainer().train(5)
    assert isinstance(value, float)


def test_average_strategy_covers_all_infosets():
    t = make_trainer()
    t.train(10)
    strategy = t.average_strategy()
    assert len(strategy) == 12
    for probs in strategy.values():
        assert sum(probs.values()) == pytest.approx(1.0)


def test_running_value_approaches_game_value():
    value = make_trainer().train(2000)
    assert value == pytest.approx(KUHN_GAME_VALUE, abs=0.006)
