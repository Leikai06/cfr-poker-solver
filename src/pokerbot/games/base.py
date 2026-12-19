"""The contract every game must follow so CFR can solve it.

CFR never knows it is playing Kuhn poker. It only asks questions like "is the
hand over?", "whose turn is it?" and "what can they do?". Any game that can
answer these questions can be plugged in, such as Kuhn and Leduc.

Coming from C++:
- `class Game(ABC)` with `@abstractmethod` is like a C++ class with pure
  virtual functions (`virtual bool is_terminal(...) = 0;`). Python refuses to
  create a `Game()` directly, and a subclass can only be created once it
  defines every abstract method.
- Type hints such as `-> bool` or `list[str]` are documentation that editors
  and tools understand. Python does NOT enforce them at runtime.
- `Any` means "any type". States are game-specific (Kuhn uses a small
  dataclass), so the interface doesn't pin them down.
- `self` is Python's explicit `this`. Every method lists it first.
"""

from abc import ABC, abstractmethod
from typing import Any

# A strategy for every information set:
#   {infoset key: {action: probability}}
# e.g. {"K": {"p": 0.2, "b": 0.8}, "Jb": {"p": 1.0, "b": 0.0}, ...}
# Like std::map<std::string, std::map<std::string, double>>, but a Python dict
# is a hash map (closer to std::unordered_map).
Strategy = dict[str, dict[str, float]]


class Game(ABC):
    """A two-player, zero-sum game with chance events and hidden information.

    A "state" is everything about one moment in one hand: all the cards
    (including the ones a player can't see) and every action so far. States
    must be treated as immutable: `next_state` returns a new state and never
    changes the old one, because CFR's recursion keeps the parent state
    around while it explores each child.
    """

    num_players = 2

    @abstractmethod
    def initial_state(self) -> Any:
        """The state before anything has happened (usually before the deal)."""

    @abstractmethod
    def is_terminal(self, state: Any) -> bool:
        """True when the hand is over and `utility` can be asked."""

    @abstractmethod
    def is_chance_node(self, state: Any) -> bool:
        """True when the next event is random (cards being dealt), not a choice.

        Chance nodes can appear anywhere, not only at the start: Leduc poker
        deals a public card after the first betting round.
        """

    @abstractmethod
    def chance_outcomes(self, state: Any) -> list[tuple[Any, float]]:
        """At a chance node: every possible outcome with its probability.

        Returns a list of (outcome, probability) pairs whose probabilities sum
        to 1. Each outcome can be passed to `next_state` as the "action".
        """

    @abstractmethod
    def current_player(self, state: Any) -> int:
        """At a decision node: whose turn it is, 0 or 1."""

    @abstractmethod
    def legal_actions(self, state: Any) -> list[str]:
        """At a decision node: the actions the current player may take.

        All states that share an infoset_key must have the same set of legal
        actions. CFR keeps one set of totals per key, with one entry per
        action, and creates it from the first such state it visits. The
        entries are stored by action name, so CFR doesn't rely on the order.
        Best response uses it only to break ties: of equally good actions it
        takes the first. Its value is the same whichever one it takes.
        """

    @abstractmethod
    def next_state(self, state: Any, action: Any) -> Any:
        """The new state after `action` (a player action or a chance outcome).

        Must not modify `state`.
        """

    @abstractmethod
    def utility(self, state: Any, player: int) -> float:
        """At a terminal state: how many chips `player` won (negative = lost).

        Zero-sum: utility(state, 0) == -utility(state, 1).
        """

    @abstractmethod
    def infoset_key(self, state: Any) -> str:
        """A string naming what the player to act knows at this state.

        CFR learns one strategy per key, so the keys must follow three rules:

        1. States the player CAN'T tell apart share a key. If only the
           opponent's hidden card differs, the key must be the same. This is
           how CFR models "you can't see the other player's cards".
        2. States the player CAN tell apart have different keys. That covers
           everything they have seen or done this hand, including their own
           earlier actions and earlier betting rounds. (This is called
           perfect recall: players never forget.)
        3. The two players' keys never collide, because both players' entries
           live in the same dict. In Kuhn the history takes care of this: its
           length says whose turn it is.

        Example: in Leduc, which has two betting rounds and deals a public
        card between them, the key needs the player's own card, the public
        card, and the betting from BOTH rounds.

        Be careful with rules 2 and 3, because breaking them usually raises
        no error:
        - Break rule 2, and the best responder in exploitability.py forgets
          things too. It wins less than a real opponent would, so
          exploitability comes out too low and a weak strategy looks good.
        - Break rule 3, and two different decisions add to the same regrets
          and are forced to share one strategy, so CFR learns a bad one.
        """
