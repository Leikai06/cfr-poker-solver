"""The rules of Leduc poker.

Run just these tests with:
    .venv/bin/pytest tests/test_leduc_rules.py -v
"""

import pytest

from pokerbot.eval.expected_value import expected_value
from pokerbot.games.leduc import (
    CALL,
    FOLD,
    JACK,
    KING,
    QUEEN,
    RAISE,
    LeducPoker,
    LeducState,
)

game = LeducPoker()

# Histories that can come before a betting round: nothing (round 1), or a
# finished round 1. They include odd and even lengths and 0, 1 and 2 raises,
# so a rule that forgets to start afresh in round 2 is caught.
ROUND_PREFIXES = ["", "cc/", "rc/", "crc/", "rrc/", "crrc/"]


def s(cards, public, history):
    return LeducState(cards, public, history)


def in_round(prefix, betting):
    """A state with `betting` in the current round, after `prefix`."""
    public = QUEEN if prefix else None
    return s((KING, JACK), public, prefix + betting)


def all_states():
    """Every state in the game tree, found by walking it from the start."""
    found = []
    to_visit = [game.initial_state()]
    while to_visit:
        state = to_visit.pop()
        found.append(state)
        if game.is_terminal(state):
            continue
        if game.is_chance_node(state):
            actions = [outcome for outcome, _ in game.chance_outcomes(state)]
        else:
            actions = game.legal_actions(state)
        to_visit.extend(game.next_state(state, action) for action in actions)
    return found


def decision_states():
    return [
        state
        for state in all_states()
        if not game.is_terminal(state) and not game.is_chance_node(state)
    ]


# --- Dealing ---------------------------------------------------------------


def test_private_deals():
    assert game.is_chance_node(game.initial_state())
    outcomes = game.chance_outcomes(game.initial_state())
    assert len(outcomes) == 9
    assert len(dict(outcomes)) == 9  # no deal listed twice
    assert sum(prob for _, prob in outcomes) == pytest.approx(1.0)
    for (card0, card1), prob in outcomes:
        assert prob == pytest.approx(1 / 15 if card0 == card1 else 2 / 15)


@pytest.mark.parametrize(
    "cards, expected",
    [
        ((KING, KING), {JACK: 1 / 2, QUEEN: 1 / 2}),  # both kings are gone
        ((KING, JACK), {KING: 1 / 4, JACK: 1 / 4, QUEEN: 1 / 2}),
    ],
)
def test_public_card_probabilities(cards, expected):
    assert dict(game.chance_outcomes(s(cards, None, "cc"))) == pytest.approx(expected)


def test_deal_sets_private_cards():
    assert game.next_state(game.initial_state(), (KING, KING)) == s((KING, KING), None, "")


def test_public_card_starts_round_two():
    assert game.next_state(s((KING, JACK), None, "rc"), QUEEN) == s((KING, JACK), QUEEN, "rc/")


def test_public_card_is_dealt_exactly_when_round_one_ends_without_a_fold():
    histories = {
        state.history for state in all_states() if state.cards and game.is_chance_node(state)
    }
    assert histories == {"cc", "rc", "crc", "rrc", "crrc"}


# --- Betting ---------------------------------------------------------------


@pytest.mark.parametrize("prefix", ROUND_PREFIXES)
@pytest.mark.parametrize(
    "betting, actions",
    [
        ("", ["c", "r"]),
        ("c", ["c", "r"]),
        ("r", ["f", "c", "r"]),
        ("cr", ["f", "c", "r"]),
        ("rr", ["f", "c"]),
        ("crr", ["f", "c"]),
    ],
)
def test_legal_actions(prefix, betting, actions):
    assert game.legal_actions(in_round(prefix, betting)) == actions


@pytest.mark.parametrize("prefix", ROUND_PREFIXES)
@pytest.mark.parametrize(
    "betting, player", [("", 0), ("cr", 0), ("rr", 0), ("c", 1), ("r", 1), ("crr", 1)]
)
def test_current_player(prefix, betting, player):
    assert game.current_player(in_round(prefix, betting)) == player


def test_action_appends_to_history():
    assert game.next_state(s((KING, JACK), QUEEN, "rc/c"), RAISE) == s(
        (KING, JACK), QUEEN, "rc/cr"
    )


@pytest.mark.parametrize(
    "state, action",
    [
        (LeducState(), (KING, JACK)),
        (LeducState((KING, JACK), None, "r"), CALL),
        (LeducState((KING, JACK), None, "rc"), QUEEN),
    ],
)
def test_next_state_does_not_change_its_input(state, action):
    before = LeducState(state.cards, state.public, state.history)
    game.next_state(state, action)
    assert state == before


# --- Payoffs ---------------------------------------------------------------


@pytest.mark.parametrize(
    "card0, card1, public, history, p0_wins",
    [
        (KING, JACK, QUEEN, "cc/cc", 1),
        (JACK, KING, JACK, "cc/cc", 1),         # a pair of jacks beats a king
        (KING, JACK, JACK, "cc/cc", -1),        # the same for player 1
        (QUEEN, QUEEN, KING, "rrc/rrc", 0),     # equal cards tie
        (KING, JACK, QUEEN, "rc/rc", 7),        # 1 + 2 + 4
        (JACK, KING, QUEEN, "rrc/rrc", -13),    # 1 + 2*2 + 2*4
        (KING, JACK, QUEEN, "crrc/crrc", 13),
        (KING, JACK, None, "rf", 1),            # folds in round 1
        (KING, JACK, None, "crf", -1),
        (KING, JACK, None, "rrf", -3),
        (KING, JACK, None, "crrf", 3),
        (KING, JACK, QUEEN, "cc/rf", 1),        # folds in round 2
        (KING, JACK, QUEEN, "rc/crf", -3),
        (KING, JACK, QUEEN, "rc/rrf", -7),
    ],
)
def test_utility_cases(card0, card1, public, history, p0_wins):
    state = s((card0, card1), public, history)
    assert game.is_terminal(state)
    assert game.utility(state, 0) == p0_wins
    assert game.utility(state, 1) == -p0_wins


# --- Information sets ------------------------------------------------------


@pytest.mark.parametrize(
    "cards, public, history, key",
    [
        ((KING, JACK), None, "", "K:"),
        ((JACK, KING), None, "r", "K:r"),  # player 1 to act holds the king
        ((KING, JACK), QUEEN, "rc/", "KQ:rc/"),
        ((KING, JACK), QUEEN, "rc/cr", "KQ:rc/cr"),
    ],
)
def test_infoset_keys(cards, public, history, key):
    assert game.infoset_key(s(cards, public, history)) == key


def test_infoset_key_hides_the_opponents_card():
    for state in decision_states():
        player = game.current_player(state)
        for other_card in (JACK, QUEEN, KING):
            cards = list(state.cards)
            cards[1 - player] = other_card
            other = s(tuple(cards), state.public, state.history)
            assert game.infoset_key(other) == game.infoset_key(state)


def test_infoset_key_remembers_round_one_betting():
    keys = {
        game.infoset_key(in_round(prefix, "")) for prefix in ["cc/", "rc/", "crc/", "rrc/", "crrc/"]
    }
    assert len(keys) == 5


def test_walking_the_tree_finds_288_information_sets():
    keys = {0: set(), 1: set()}
    actions_at = {}
    for state in decision_states():
        key = game.infoset_key(state)
        keys[game.current_player(state)].add(key)
        actions = game.legal_actions(state)
        assert actions_at.setdefault(key, actions) == actions
    assert len(keys[0]) == 144
    assert len(keys[1]) == 144
    assert keys[0].isdisjoint(keys[1])
    assert len(actions_at) == 288


# --- Mistakes are reported -------------------------------------------------


@pytest.mark.parametrize("prefix", ROUND_PREFIXES)
@pytest.mark.parametrize(
    "betting, action",
    [
        ("", "x"),
        ("", FOLD),  # no bet to face
        ("c", FOLD),
        ("rr", RAISE),  # a third raise
        ("crr", RAISE),
    ],
)
def test_illegal_action_raises(prefix, betting, action):
    with pytest.raises(ValueError, match=f"illegal action '{action}'"):
        game.next_state(in_round(prefix, betting), action)


@pytest.mark.parametrize("public, history", [(None, "rf"), (QUEEN, "cc/cc"), (QUEEN, "cc/rf")])
def test_action_after_hand_is_over_raises(public, history):
    with pytest.raises(ValueError, match="hand is over"):
        game.next_state(s((KING, JACK), public, history), CALL)


@pytest.mark.parametrize("deal", [(KING, 3), (KING,), (KING, KING, KING), KING, CALL])
def test_impossible_deal_raises(deal):
    with pytest.raises(ValueError, match="invalid deal"):
        game.next_state(game.initial_state(), deal)


@pytest.mark.parametrize(
    "public, shown",
    [
        (KING, "K"),
        (3, "3 (not a rank)"),
        (-1, "-1 (not a rank)"),  # CARD_NAMES[-1] would be "K"
        (CALL, "'c' (not a rank)"),
        (None, "None (not a rank)"),
    ],
)
def test_public_card_not_in_the_deck_raises(public, shown):
    with pytest.raises(ValueError) as raised:
        game.next_state(s((KING, KING), None, "cc"), public)
    assert str(raised.value) == (
        f"invalid public card {shown}: the ranks left in the deck are J, Q"
    )


@pytest.mark.parametrize(
    "state",
    [
        LeducState(),
        LeducState((KING, JACK), None, "r"),
        LeducState((KING, JACK), None, "cc"),  # waiting for the public card
        LeducState((KING, JACK), QUEEN, "cc/"),
        LeducState((KING, JACK), QUEEN, "cc/cr"),
    ],
)
def test_utility_of_unfinished_hand_raises(state):
    with pytest.raises(ValueError, match="hand is not over"):
        game.utility(state, 0)


# --- Exact values, using the same evaluator as Kuhn ------------------------


def play_always(choose):
    """The strategy that plays `choose(player, legal actions)` everywhere."""
    strategy = {}
    for state in decision_states():
        actions = game.legal_actions(state)
        chosen = choose(game.current_player(state), actions)
        strategy[game.infoset_key(state)] = {a: 1.0 if a == chosen else 0.0 for a in actions}
    return strategy


def test_always_check_or_call_is_worth_zero():
    strategy = play_always(lambda player, actions: CALL)
    assert expected_value(game, strategy) == pytest.approx(0.0)


def test_always_raising_against_always_folding_wins_the_ante():
    def choose(player, actions):
        wanted = RAISE if player == 0 else FOLD
        return wanted if wanted in actions else CALL

    assert expected_value(game, play_always(choose)) == pytest.approx(1.0)
