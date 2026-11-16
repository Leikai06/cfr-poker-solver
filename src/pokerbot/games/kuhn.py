"""Kuhn poker: the smallest interesting poker game.

STEP 1 of LEARNING.md. Fill in every method that says `raise NotImplementedError`.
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

        TODO: the only random event in Kuhn is the deal, which happens when
        nobody has cards yet.
        """
        raise NotImplementedError

    def chance_outcomes(self, state: KuhnState) -> list[tuple[tuple[int, int], float]]:
        """Every possible deal, with its probability.

        TODO:
        - A deal is (player 0's card, player 1's card) with the two cards
          different. List all of them. (How many are there?)
        - Each is equally likely. Return a list of (deal, probability) pairs.

        Python hint: two nested `for` loops work fine, or try a list
        comprehension: `[(a, b) for a in ... for b in ... if a != b]`.
        """
        raise NotImplementedError

    def next_state(self, state: KuhnState, action) -> KuhnState:
        """The state after a deal (at the chance node) or an action.

        TODO:
        - At the chance node, `action` is a deal tuple like (KING, JACK).
          Return a state holding those cards and an empty history.
          Raise ValueError if it isn't one of the deals from chance_outcomes.
        - At a terminal state, raise ValueError (the hand is over).
        - Otherwise `action` must be in legal_actions(state), or raise
          ValueError. Return a NEW state with the action added to the history.

        Never modify `state`: frozen dataclasses won't let you anyway.
        """
        raise NotImplementedError

    def is_terminal(self, state: KuhnState) -> bool:
        """True if the hand is over (see the five endings in the table above)."""
        raise NotImplementedError

    def current_player(self, state: KuhnState) -> int:
        """Whose turn it is: 0 or 1.

        TODO: players strictly alternate, starting with player 0. What does
        the length of the history tell you?
        """
        raise NotImplementedError

    def legal_actions(self, state: KuhnState) -> list[str]:
        """The actions available at a decision node: always [PASS, BET].

        In Kuhn, "pass" means check when there's no bet to face and fold when
        there is; "bet" means bet or call. That's why two actions are enough.
        Keep this exact order: CFR stores one number per action.
        """
        raise NotImplementedError

    def utility(self, state: KuhnState, player: int) -> float:
        """Chips won by `player` in a finished hand (negative = lost).

        TODO:
        - Raise ValueError if the hand isn't over.
        - Work out player 0's winnings from the table at the top of this file:
          a fold ends it for 1 chip; a showdown pays 1 ("pp") or 2 (a call),
          to whoever holds the higher card.
        - The game is zero-sum: player 1 gets exactly the negative.
        """
        raise NotImplementedError

    def infoset_key(self, state: KuhnState) -> str:
        """What the player to act knows: their card letter + the history.

        Examples: player 0 holding Q at the start -> "Q"; player 1 holding K
        after a pass -> "Kp".

        TODO: find whose turn it is, look up THAT player's card, and turn it
        into a letter with CARD_NAMES.
        """
        raise NotImplementedError
