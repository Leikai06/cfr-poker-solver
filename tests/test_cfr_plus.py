"""Step 10: CFR+, the faster version of CFR.

Run just these tests with:
    .venv/bin/pytest tests/test_cfr_plus.py -v

The first half checks each change by itself, on Kuhn, with numbers small
enough to work out by hand. The second half trains and checks the result. One
Leduc training run is shared by the tests that need it, and takes a few
seconds.
"""

import copy
from types import SimpleNamespace

import pytest

from pokerbot.cfr.infoset import InfoSetNode
from pokerbot.cfr.plus import CFRPlusTrainer, reset_negative_regrets
from pokerbot.cfr.trainer import CFRTrainer
from pokerbot.eval.expected_value import expected_value
from pokerbot.eval.exploitability import exploitability
from pokerbot.eval.kuhn_equilibrium import KUHN_GAME_VALUE, check_kuhn_equilibrium
from pokerbot.games.kuhn import KuhnPoker
from pokerbot.games.leduc import LeducPoker
from pokerbot.train_leduc import LEDUC_GAME_VALUE, guaranteed_range

KUHN_KEYS = {
    0: ["J", "Q", "K", "Jpb", "Qpb", "Kpb"],
    1: ["Jp", "Qp", "Kp", "Jb", "Qb", "Kb"],
}


def make_trainer():
    return CFRPlusTrainer(KuhnPoker())


@pytest.mark.parametrize(
    "before, after",
    [
        ([-2.0, 0.0, 3.5], [0.0, 0.0, 3.5]),
        ([-2.0, -0.25, -7.0], [0.0, 0.0, 0.0]),
        ([2.0, 0.25, 7.0], [2.0, 0.25, 7.0]),
    ],
    ids=["mixed", "all negative", "all positive"],
)
def test_reset_negative_regrets(before, after):
    actions = ["f", "c", "r"]
    node = InfoSetNode(actions)
    node.regret_sum = dict(zip(actions, before))
    node.strategy_sum = {"f": 1.0, "c": 2.0, "r": 3.0}
    reset_negative_regrets(node)
    assert node.regret_sum == dict(zip(actions, after))
    assert node.strategy_sum == {"f": 1.0, "c": 2.0, "r": 3.0}


def test_no_regret_is_negative_after_any_iteration():
    t = make_trainer()
    for _ in range(50):
        t.train_iteration()
        for key, node in t.nodes.items():
            assert min(node.regret_sum.values()) >= 0, (t.iterations_done, key)


@pytest.mark.parametrize("player", [0, 1])
def test_a_pass_updates_only_one_player(player):
    t = make_trainer()
    t.train(3)
    before = copy.deepcopy(t.nodes)
    t.train_pass(player)
    for key in KUHN_KEYS[1 - player]:
        assert t.nodes[key].regret_sum == before[key].regret_sum, key
        assert t.nodes[key].strategy_sum == before[key].strategy_sum, key
    # The updated player's own totals did move, so this wasn't a pass that does nothing.
    own = KUHN_KEYS[player]
    assert any(t.nodes[key].regret_sum != before[key].regret_sum for key in own)
    assert any(t.nodes[key].strategy_sum != before[key].strategy_sum for key in own)


def test_regrets_are_reset_after_the_pass_not_on_every_visit():
    """Player 0's first pass, at "Qpb": holds Q, checked, and faces a bet.

    Everyone still plays 50/50. The pass visits "Qpb" twice, once per card
    player 1 can hold. Each visit has weight 1/6 (the deal) x 1/2 (player 1
    bets) = 1/12. Folding ("p") always loses 1.

    - Against J: calling wins 2, so 50/50 is worth (-1 + 2) / 2 = 0.5.
      Regrets: fold (-1 - 0.5) / 12 = -1/8, call (2 - 0.5) / 12 = +1/8.
    - Against K: calling loses 2, so 50/50 is worth (-1 - 2) / 2 = -1.5.
      Regrets: fold (-1 + 1.5) / 12 = +1/24, call (-2 + 1.5) / 12 = -1/24.

    Added up first: fold -1/8 + 1/24 = -1/12, call 1/8 - 1/24 = 1/12. Then the
    reset makes fold 0, so next time player 0 always calls.

    Resetting on every visit gives a different answer. The J deal comes first,
    and fold's -1/8 becomes 0 right there. The K deal then adds 1/24, and fold
    ends at 1/24 instead of 0: the pass forgot how bad folding was against J.
    """
    t = make_trainer()
    t.train_pass(0)
    assert t.nodes["Qpb"].regret_sum == pytest.approx({"p": 0.0, "b": 1 / 12})


def test_player_1_plays_against_player_0s_new_strategy():
    """Iteration 1, worked out by hand.

    Player 0's pass leaves a regret of +1/8 for betting with every card (the
    same numbers as in test_both_players_update_in_the_same_pass, in
    test_step4_training.py). So in player 1's pass, player 0 always bets.

    - "Kp" (player 0 checked) can't happen any more, so its regrets stay 0.
      Plain CFR has 1/24 for betting here.
    - "Kb" (player 0 bet): calling wins 2 and folding loses 1, so 50/50 is
      worth 0.5 and calling has a regret of 1.5. Two deals, each with
      probability 1/6 x 1 (player 0 always bets): 2 x 1/6 x 1.5 = 1/2. Plain
      CFR has 1/4, because there player 0 bets only half the time.

    The iteration returns the values from this second pass. Player 1 folds
    half the time (player 0 wins 1) and calls half the time (2 chips, equally
    often won and lost), so player 0 gets 1/2 x 1 + 1/2 x 0 = 0.5.
    """
    t = make_trainer()
    values = t.train_iteration()
    assert t.nodes["Kp"].regret_sum == {"p": 0.0, "b": 0.0}
    assert t.nodes["Kb"].regret_sum == pytest.approx({"p": 0.0, "b": 1 / 2})
    assert values == pytest.approx((0.5, -0.5))


def test_iteration_t_counts_t_times_in_the_strategy_total():
    """strategy_sum after 2 iterations, worked out by hand.

    At a player's first decision their own reach is 1, so a visit in iteration
    t adds t x strategy. Each key is visited twice per pass, once per card the
    opponent can hold, so everything is added twice:

        2 x (1 x (iteration 1's strategy) + 2 x (iteration 2's strategy))

    Iteration 1 is 50/50. In iteration 2, player 0 always bets with J (see the
    test above), and player 1, facing a bet with J, always folds ("p"):
    folding loses 1 and calling loses 2 against either card.

        "J":  pass 2 x (0.5 + 2 x 0) = 1,  bet  2 x (0.5 + 2 x 1) = 5
        "Jb": fold 2 x (0.5 + 2 x 1) = 5,  call 2 x (0.5 + 2 x 0) = 1

    "Jpb" (player 0 checked J, then player 1 bet) shows that own reach counts
    too: a visit adds t x own reach x strategy. In iteration 1, player 0 checks
    J half the time, so each action gets 2 x (1 x 0.5 x 0.5) = 0.5. In
    iteration 2, player 0 never checks J, so own reach is 0 and nothing is
    added. Without own reach it would be fold 5, call 1, like "Jb".
    """
    t = make_trainer()
    t.train(2)
    assert t.nodes["J"].strategy_sum == pytest.approx({"p": 1.0, "b": 5.0})
    assert t.nodes["Jb"].strategy_sum == pytest.approx({"p": 5.0, "b": 1.0})
    assert t.nodes["Jpb"].strategy_sum == pytest.approx({"p": 0.5, "b": 0.5})


def test_training_in_two_calls_is_the_same_as_in_one():
    split, whole = make_trainer(), make_trainer()
    split.train(2)
    split.train(3)
    whole.train(5)
    assert split.iterations_done == whole.iterations_done == 5  # not 10: two passes, one iteration
    assert split.average_strategy() == whole.average_strategy()


# The full run: does it find the right answer, and faster than CFR?

KUHN_PASSES = 2_000
LEDUC_ITERATIONS = 200  # 400 passes


@pytest.fixture(scope="module")
def kuhn_strategy():
    trainer = make_trainer()
    trainer.train(KUHN_PASSES // 2)  # an iteration is two passes
    return trainer.average_strategy()


def test_kuhn_matches_the_known_equilibrium(kuhn_strategy):
    assert check_kuhn_equilibrium(kuhn_strategy, tol=0.01) == []
    assert expected_value(KuhnPoker(), kuhn_strategy) == pytest.approx(KUHN_GAME_VALUE, abs=0.001)


def test_kuhn_beats_cfr_with_the_same_number_of_passes(kuhn_strategy):
    cfr = CFRTrainer(KuhnPoker())
    cfr.train(KUHN_PASSES)  # an iteration is one pass
    plus_exploitability = exploitability(KuhnPoker(), kuhn_strategy)
    cfr_exploitability = exploitability(KuhnPoker(), cfr.average_strategy())
    assert plus_exploitability < cfr_exploitability / 5  # observed: 0.00009 against 0.00529


@pytest.fixture(scope="module")
def leduc():
    game = LeducPoker()
    trainer = CFRPlusTrainer(game)
    trainer.train(LEDUC_ITERATIONS)
    strategy = trainer.average_strategy()
    return SimpleNamespace(game=game, strategy=strategy)


def test_leduc_exploitability_is_small(leduc):
    assert len(leduc.strategy) == 288
    assert exploitability(leduc.game, leduc.strategy) < 0.01  # observed: 0.00500


def test_leduc_value_is_close_to_the_known_value(leduc):
    value = expected_value(leduc.game, leduc.strategy)
    assert value == pytest.approx(LEDUC_GAME_VALUE, abs=0.002)  # observed: 0.00025 away


def test_leduc_guaranteed_range_contains_the_known_value(leduc):
    low, high = guaranteed_range(leduc.game, leduc.strategy)  # observed: -0.0922 to -0.0822
    assert low <= LEDUC_GAME_VALUE <= high
