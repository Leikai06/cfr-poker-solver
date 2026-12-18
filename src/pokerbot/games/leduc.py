"""Leduc poker: a small step from Kuhn toward real poker.

The rules of the game, written against the `Game` interface in base.py.
Tests: .venv/bin/pytest tests/test_leduc_rules.py -v

Compared with Kuhn there is a second betting round, a public card that both
players can use, raises, pairs and ties.

Rules
-----
- Deck: six cards, two each of Jack, Queen, King (J < Q < K). Two players.
  Each antes 1 chip.
- Each player gets one private card, then round 1 of betting. One public card
  is dealt face up, then round 2 of betting, then the showdown.
- Player 0 acts first in both rounds.
- Showdown: a private card that pairs the public card wins. Otherwise the
  higher private card wins. Equal private cards tie, and nobody wins anything.

Actions are `f` = fold, `c` = check or call, `r` = bet or raise. A raise first
matches the opponent's chips, then adds 2 more in round 1 or 4 more in round 2.
Each round allows at most two raises, counting the first bet as a raise.
Folding is only allowed when there is a bet to face.

One betting round can go like this (the public card is dealt after round 1,
the showdown comes after round 2):

    betting                              what happened
    ----------------------------------   ------------------------------
    "cc"                                 both check: round over
    "rc", "crc", "rrc", "crrc"           the last raise is called: round over
    "rf", "crf", "rrf", "crrf"           the last raise is folded to: hand over

The history joins the rounds with a `/`, which is added when the public card is
dealt. "rc/cr" means: bet, call, public card, check, bet.

The winner gains what the loser put in: from 1 chip (the ante) up to 13 (the
ante, two raises of 2 and two raises of 4).

Cards are ranks, with no suits. Which of the two kings you hold never matters,
so the chance probabilities account for the two copies instead.

Information sets: the player to act sees their own card, the public card once
it is dealt, and all the betting so far. The key is written in that order, with
a `:` before the betting:

    "K:"         holding K, first to act
    "K:r"        holding K, facing a bet in round 1
    "KQ:rc/cr"   holding K, public card Q; round 1 was bet, call;
                 round 2 so far is check, bet

That's 288 information sets, 144 for each player.

Coming from C++
---------------
- `int | None` means "an int, or None", a bit like `std::optional<int>`. Test
  for it with `is None`, not with `if not public`: JACK is 0, and 0 counts as
  false.
- `"rc/cr".split("/")` gives the list `["rc", "cr"]`. If the string ends with
  the separator, the last piece is empty: `"rc/".split("/")` is `["rc", ""]`.
- A negative index counts from the end: `pieces[-1]` is like `pieces.back()`.
- `for turn, action in enumerate(betting)` gives each item with its index, and
  `zip(a, b)` walks two sequences side by side, stopping at the shorter one.
- Tuples compare item by item, like `std::pair`: `(True, JACK) > (False, KING)`
  because True (1) is bigger than False (0).
"""

from dataclasses import dataclass

from pokerbot.games.base import Game
from pokerbot.games.kuhn import CARD_NAMES, JACK, KING, QUEEN

DECK = (JACK, JACK, QUEEN, QUEEN, KING, KING)

FOLD, CALL, RAISE = "f", "c", "r"

ANTE = 1
RAISE_SIZES = (2, 4)  # chips added by a raise in round 1 and in round 2
MAX_RAISES = 2  # per round, counting the first bet


@dataclass(frozen=True)
class LeducState:
    """One moment in a hand of Leduc poker.

    cards:   () before the deal, then (player 0's card, player 1's card).
    public:  the public card, or None until it is dealt.
    history: the betting so far, with "/" between the rounds, e.g. "rc/cr".
    """

    cards: tuple[int, ...] = ()
    public: int | None = None
    history: str = ""


class LeducPoker(Game):
    def initial_state(self) -> LeducState:
        return LeducState()

    def is_chance_node(self, state: LeducState) -> bool:
        """True before the private deal, and when the public card is due.

        The public card is due once round 1 of betting is finished. If round 1
        ended with a fold instead, the hand is over and no card is dealt.
        """
        if len(state.cards) == 0:
            return True
        return state.public is None and _betting_is_settled(state.history)

    def chance_outcomes(self, state: LeducState) -> list[tuple[tuple[int, int] | int, float]]:
        """Every possible deal, with its probability.

        Before the private deal, an outcome is a pair (player 0's card, player
        1's card). All 9 pairs are possible, but not equally likely: after
        player 0 gets a king, 1 king and 2 queens are left among the 5 cards,
        so (K, Q) is twice as likely as (K, K): 2/15 against 1/15.

        After round 1, an outcome is the public card's rank. Ranks with no
        copies left are not in the list.
        """
        if len(state.cards) == 0:
            outcomes = []
            for card0, prob0 in _draw_probabilities(()):
                for card1, prob1 in _draw_probabilities((card0,)):
                    outcomes.append(((card0, card1), prob0 * prob1))
            return outcomes
        return _draw_probabilities(state.cards)

    def next_state(self, state: LeducState, action) -> LeducState:
        """The state after a deal (at a chance node) or an action.

        - At a chance node, `action` is one of the outcomes from
          chance_outcomes: a pair like (KING, JACK) at the start, or a rank
          like QUEEN for the public card. Dealing the public card also adds
          the "/" that starts round 2. Raises ValueError for anything else,
          such as a third king.
        - At a terminal state, raises ValueError (the hand is over).
        - Otherwise `action` must be in legal_actions(state), or ValueError
          is raised. Returns a NEW state with the action added to the history.
        """
        if self.is_chance_node(state):
            possible = [outcome for outcome, _ in self.chance_outcomes(state)]
            if len(state.cards) == 0:
                if action not in possible:
                    raise ValueError(f"invalid deal {action!r}: expected two cards from the deck")
                return LeducState(action, None, "")
            if action not in possible:
                is_rank = isinstance(action, int) and action in DECK
                shown = CARD_NAMES[action] if is_rank else f"{action!r} (not a rank)"
                ranks_left = ", ".join(CARD_NAMES[rank] for rank in possible)
                raise ValueError(
                    f"invalid public card {shown}: the ranks left in the deck are {ranks_left}"
                )
            return LeducState(state.cards, action, state.history + "/")
        if self.is_terminal(state):
            raise ValueError(f"cannot play {action!r}: hand is over (history {state.history!r})")
        if action not in self.legal_actions(state):
            raise ValueError(f"illegal action {action!r} at history {state.history!r}")
        return LeducState(state.cards, state.public, state.history + action)

    def is_terminal(self, state: LeducState) -> bool:
        """True after a fold, or once round 2 of betting is finished."""
        if state.history.endswith(FOLD):
            return True
        return state.public is not None and _betting_is_settled(state.history)

    def current_player(self, state: LeducState) -> int:
        """Whose turn it is: 0 or 1.

        Players alternate within a round, and player 0 starts both rounds. So
        only the current round's length counts: round 1 may have had an odd
        number of actions.
        """
        return len(_current_round(state.history)) % 2

    def legal_actions(self, state: LeducState) -> list[str]:
        """The actions available at a decision node, always in the order f, c, r.

        Folding needs a bet to face, which means the last action in this round
        was a raise. Raising needs a raise left in this round.
        """
        betting = _current_round(state.history)
        actions = [CALL]
        if betting.endswith(RAISE):
            actions.insert(0, FOLD)
        if betting.count(RAISE) < MAX_RAISES:
            actions.append(RAISE)
        return actions

    def utility(self, state: LeducState, player: int) -> float:
        """Chips won by `player` in a finished hand (negative = lost).

        Raises ValueError if the hand isn't over. Otherwise the winner gains
        what the loser put in, and a tie is worth 0. The game is zero-sum, so
        player 1 gets exactly the negative of player 0's result.
        """
        if not self.is_terminal(state):
            raise ValueError(f"hand is not over (history {state.history!r})")

        chips = _chips_put_in(state.history)
        if state.history.endswith(FOLD):
            # Only a player facing a bet can fold, so the folder put in less.
            player0_result = chips[1] if chips[1] < chips[0] else -chips[0]
        else:
            # A pair beats any other hand; without one, the higher card wins.
            hand0, hand1 = [(card == state.public, card) for card in state.cards]
            if hand0 == hand1:
                player0_result = 0
            else:
                player0_result = chips[1] if hand0 > hand1 else -chips[0]

        return player0_result if player == 0 else -player0_result

    def infoset_key(self, state: LeducState) -> str:
        """What the player to act knows: own card, public card, ":", history.

        The history covers both rounds, because players remember round 1 (rule
        2 in base.py). It also keeps the two players' keys apart (rule 3): the
        same history always means the same player is to act.
        """
        own_card = state.cards[self.current_player(state)]
        public = "" if state.public is None else CARD_NAMES[state.public]
        return f"{CARD_NAMES[own_card]}{public}:{state.history}"


def _draw_probabilities(dealt: tuple[int, ...]) -> list[tuple[int, float]]:
    """Each rank that can be dealt next, with its probability.

    `dealt` holds the cards already out of the deck.
    """
    cards_left = len(DECK) - len(dealt)
    outcomes = []
    for rank in (JACK, QUEEN, KING):
        copies_left = DECK.count(rank) - dealt.count(rank)
        if copies_left > 0:
            outcomes.append((rank, copies_left / cards_left))
    return outcomes


def _current_round(history: str) -> str:
    """The betting in the round being played: "rc/cr" -> "cr", "rc/" -> ""."""
    return history.split("/")[-1]


def _betting_is_settled(history: str) -> bool:
    """True when the current round ended with a call or with two checks.

    Any `c` ends the round except one that opens it: after a first check the
    other player still gets to act.
    """
    betting = _current_round(history)
    return len(betting) >= 2 and betting.endswith(CALL)


def _chips_put_in(history: str) -> list[int]:
    """The chips each player has put in so far, antes included.

    Replays the betting: a call matches the opponent's chips, and a raise
    matches them and adds the round's raise size. A check is a call with
    nothing to match, so it needs no special case.
    """
    chips = [ANTE, ANTE]
    for betting, raise_size in zip(history.split("/"), RAISE_SIZES):
        for turn, action in enumerate(betting):
            player = turn % 2
            opponent = 1 - player
            if action == CALL:
                chips[player] = chips[opponent]
            elif action == RAISE:
                chips[player] = chips[opponent] + raise_size
    return chips
