"""Kuhn poker: the smallest interesting poker game.

The rules of the game, written against the `Game` interface in base.py.
Tests: .venv/bin/pytest tests/test_step1_kuhn.py -v

Rules
-----
- Deck: Jack, Queen, King (J < Q < K). Two players. Each antes 1 chip.
- Each player gets one card; the third card is never used.
- Player 0 acts first: pass (check) or bet 1 chip.
- If player 0 passes, player 1 may pass (showdown) or bet 1 chip; after a
  bet, player 0 may pass (fold) or bet (call).
- If player 0 bets, player 1 may pass (fold) or bet (call).

The whole hand is described by an action history string, using
`p` = pass and `b` = bet. There are only five ways a hand can end:

    history   what happened                   who wins how much
    -------   -----------------------------   ------------------------
    "pp"      check, check                    higher card wins 1
    "bb"      bet, call                       higher card wins 2
    "pbb"     check, bet, call                higher card wins 2
    "bp"      bet, fold                       player 0 wins 1
    "pbp"     check, bet, fold                player 1 wins 1

Information sets: the player to act sees their own card and the history, but
NOT the opponent's card. The key is the card letter followed by the history:

    player 0:  "J", "Q", "K"          (first decision)
               "Jpb", "Qpb", "Kpb"    (checked, then faced a bet)
    player 1:  "Jp", "Qp", "Kp"       (player 0 checked)
               "Jb", "Qb", "Kb"       (player 0 bet)

That's 12 information sets, so CFR only has to learn 12 small strategies.

Coming from C++
---------------
- `JACK, QUEEN, KING = 0, 1, 2` assigns three names at once (tuple unpacking).
- `@dataclass(frozen=True)` writes the constructor, `==` and hashing for
  you, and makes fields read-only, a bit like a struct whose members are all
  `const`. To "change" a state you build a new one:
  `KuhnState(state.cards, state.history + action)`.
- Tuples, `(KING, JACK)`, are fixed-size immutable sequences, a bit like
  `std::pair` or `std::array`. `cards[0]` indexes them.
- Strings work like `std::string`, but `"pb" in {"pp", "pbb"}` (membership in
  a set) and `len(history)` are the usual idioms.
- `raise ValueError("message")` is the equivalent of
  `throw std::invalid_argument("message")`.
"""

from dataclasses import dataclass

from pokerbot.games.base import Game

JACK, QUEEN, KING = 0, 1, 2
CARD_NAMES = "JQK"  # CARD_NAMES[KING] == "K"

PASS, BET = "p", "b"

TERMINAL_HISTORIES = {"pp", "bp", "bb", "pbp", "pbb"}


@dataclass(frozen=True)
class KuhnState:
    """One moment in a hand of Kuhn poker.

    cards:   () before the deal, then (player 0's card, player 1's card).
    history: the actions so far, e.g. "pb" = player 0 passed, player 1 bet.
    """

    cards: tuple[int, ...] = ()
    history: str = ""


class KuhnPoker(Game):
    def initial_state(self) -> KuhnState:
        return KuhnState()

    def is_chance_node(self, state: KuhnState) -> bool:
        """True before the cards are dealt.

        The only random event in Kuhn is the deal, which happens when nobody
        has cards yet, so this checks for an empty `cards` tuple.
        """
        return len(state.cards) == 0

    def chance_outcomes(self, state: KuhnState) -> list[tuple[tuple[int, int], float]]:
        """Every possible deal, with its probability.

        A deal is (player 0's card, player 1's card) with the two cards
        different, so there are 3 * 2 = 6 of them, each with probability 1/6.
        Returned as a list of (deal, probability) pairs.

        Python note: the list comprehension is a compact pair of nested
        `for` loops with an `if` filter.
        """
        deals = [(a, b) for a in (JACK, QUEEN, KING) for b in (JACK, QUEEN, KING) if a != b]
        return [(deal, 1 / len(deals)) for deal in deals]

    def next_state(self, state: KuhnState, action) -> KuhnState:
        """The state after a deal (at the chance node) or an action.

        - At the chance node, `action` is a deal tuple like (KING, JACK).
          Returns a state holding those cards and an empty history. Raises
          ValueError if it isn't one of the deals from chance_outcomes.
        - At a terminal state, raises ValueError (the hand is over).
        - Otherwise `action` must be in legal_actions(state), or ValueError
          is raised. Returns a NEW state with the action added to the history.

        Never modifies `state`: frozen dataclasses won't let you anyway.
        """
        if self.is_chance_node(state):
            valid_deals = [deal for deal, _ in self.chance_outcomes(state)]
            if action not in valid_deals:
                raise ValueError(f"invalid deal {action!r}: expected two different cards")
            return KuhnState(action, "")
        if self.is_terminal(state):
            raise ValueError(f"cannot play {action!r}: hand is over (history {state.history!r})")
        if action not in self.legal_actions(state):
            raise ValueError(f"illegal action {action!r} at history {state.history!r}")
        return KuhnState(state.cards, state.history + action)

    def is_terminal(self, state: KuhnState) -> bool:
        """True if the hand is over (see the five endings in the table above)."""
        return state.history in TERMINAL_HISTORIES

    def current_player(self, state: KuhnState) -> int:
        """Whose turn it is: 0 or 1.

        Players strictly alternate, starting with player 0, so an even
        history length means player 0 and an odd length means player 1.
        """
        return len(state.history) % 2

    def legal_actions(self, state: KuhnState) -> list[str]:
        """The actions available at a decision node: always [PASS, BET].

        In Kuhn, "pass" means check when there's no bet to face and fold when
        there is; "bet" means bet or call. That's why two actions are enough.
        Every state has the same two, so states that share a key always have
        the same set of actions, which CFR needs (see base.py).
        """
        return [PASS, BET]

    def utility(self, state: KuhnState, player: int) -> float:
        """Chips won by `player` in a finished hand (negative = lost).

        Raises ValueError if the hand isn't over. Otherwise works out player
        0's winnings from the table at the top of this file: a fold ends it
        for 1 chip; a showdown pays 1 ("pp") or 2 (a call), to whoever holds
        the higher card. The game is zero-sum, so player 1 gets exactly the
        negative of player 0's result.
        """
        if not self.is_terminal(state):
            raise ValueError(f"hand is not over (history {state.history!r})")

        if state.history == "bp":  # player 1 folded
            player0_winnings = 1
        elif state.history == "pbp":  # player 0 folded
            player0_winnings = -1
        else:  # showdown: "pp" stakes 1 chip, "bb" and "pbb" stake 2
            stake = 1 if state.history == "pp" else 2
            player0_wins = state.cards[0] > state.cards[1]
            player0_winnings = stake if player0_wins else -stake

        return player0_winnings if player == 0 else -player0_winnings

    def infoset_key(self, state: KuhnState) -> str:
        """What the player to act knows: their card letter + the history.

        Examples: player 0 holding Q at the start -> "Q"; player 1 holding K
        after a pass -> "Kp". Only the acting player's own card is used, so
        states that differ only in the opponent's card share a key.
        """
        own_card = state.cards[self.current_player(state)]
        return CARD_NAMES[own_card] + state.history
