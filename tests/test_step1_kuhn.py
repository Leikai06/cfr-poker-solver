"""Step 1: the rules of Kuhn poker.

Run just these tests with:
    .venv/bin/pytest tests/test_step1_kuhn.py -v
"""

import itertools

import pytest

from pokerbot.games.kuhn import BET, JACK, KING, PASS, QUEEN, KuhnPoker, KuhnState

game = KuhnPoker()


def s(cards, history):
    return KuhnState(cards, history)


def test_root_is_chance_node():
    assert game.is_chance_node(game.initial_state())


def test_after_deal_is_not_chance_node():
    assert not game.is_chance_node(s((JACK, QUEEN), ""))


def test_six_deals_each_one_sixth():
    outcomes = game.chance_outcomes(game.initial_state())
    deals = [deal for deal, _ in outcomes]
    assert sorted(deals) == sorted(itertools.permutations([JACK, QUEEN, KING], 2))
    for _, prob in outcomes:
        assert prob == pytest.approx(1 / 6)
    assert sum(prob for _, prob in outcomes) == pytest.approx(1.0)


def test_deal_sets_cards():
    assert game.next_state(game.initial_state(), (KING, JACK)) == s((KING, JACK), "")


def test_action_appends_to_history():
    assert game.next_state(s((KING, JACK), "p"), BET) == s((KING, JACK), "pb")


def test_next_state_does_not_mutate():
    state = s((KING, JACK), "p")
    game.next_state(state, BET)
    assert state == s((KING, JACK), "p")


@pytest.mark.parametrize("history", ["pp", "bp", "bb", "pbp", "pbb"])
def test_terminal_histories(history):
    assert game.is_terminal(s((JACK, QUEEN), history))


@pytest.mark.parametrize("history", ["", "p", "b", "pb"])
def test_non_terminal_histories(history):
    assert not game.is_terminal(s((JACK, QUEEN), history))


@pytest.mark.parametrize("history, player", [("", 0), ("p", 1), ("b", 1), ("pb", 0)])
def test_current_player_alternates(history, player):
    assert game.current_player(s((JACK, QUEEN), history)) == player


@pytest.mark.parametrize("history", ["", "p", "b", "pb"])
def test_legal_actions(history):
    assert game.legal_actions(s((JACK, QUEEN), history)) == [PASS, BET]


@pytest.mark.parametrize(
    "cards, history, p0_wins",
    [
        ((KING, JACK), "pp", 1),     # both check, K beats J
        ((JACK, KING), "pp", -1),
        ((KING, JACK), "bb", 2),     # bet and call, K wins
        ((JACK, KING), "bb", -2),
        ((QUEEN, JACK), "pbb", 2),   # check, bet, call, Q wins
        ((JACK, QUEEN), "pbb", -2),
        ((JACK, KING), "bp", 1),     # player 1 folds: player 0 wins whatever the cards
        ((KING, JACK), "pbp", -1),   # player 0 folds: player 1 wins whatever the cards
    ],
)
def test_utility_cases(cards, history, p0_wins):
    state = s(cards, history)
    assert game.utility(state, 0) == p0_wins
    assert game.utility(state, 1) == -p0_wins


@pytest.mark.parametrize(
    "cards, history, key",
    [
        ((QUEEN, KING), "", "Q"),     # player 0 to act holds Q
        ((QUEEN, KING), "p", "Kp"),   # player 1 to act holds K, saw a pass
        ((QUEEN, KING), "b", "Kb"),
        ((JACK, QUEEN), "pb", "Jpb"),  # back to player 0, holding J
    ],
)
def test_infoset_keys(cards, history, key):
    assert game.infoset_key(s(cards, history)) == key


def test_infoset_key_hides_opponent_card():
    assert game.infoset_key(s((KING, JACK), "")) == game.infoset_key(s((KING, QUEEN), ""))


def test_illegal_action_raises():
    with pytest.raises(ValueError):
        game.next_state(s((JACK, QUEEN), ""), "x")


def test_invalid_deal_raises():
    with pytest.raises(ValueError):
        game.next_state(game.initial_state(), (JACK, JACK))


def test_action_after_hand_is_over_raises():
    with pytest.raises(ValueError):
        game.next_state(s((JACK, QUEEN), "pp"), BET)


def test_utility_of_unfinished_hand_raises():
    with pytest.raises(ValueError):
        game.utility(s((JACK, QUEEN), "p"), 0)
