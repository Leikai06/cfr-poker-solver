"""Regret matching: how CFR turns "I wish I had done that" into a strategy.

STEP 2 of LEARNING.md. Fill in the three methods that say `raise NotImplementedError`.
Tests: .venv/bin/pytest tests/test_step2_infoset.py -v

The idea
--------
An information set is one situation a player can be in, like "I hold a King
and my opponent just bet" (Kuhn key "Kb"). CFR keeps two running totals there,
one number per action:

regret_sum[a]
    The total "regret" for not having played action `a` in this spot: how
    much better `a` would have done than what the player actually did
    (counted in chips, weighted by how often the spot comes up). A high
    positive number means "I keep wishing I'd done `a`".

strategy_sum[a]
    A running total of how often the player has chosen `a` here, across all
    iterations. Dividing it out gives the AVERAGE strategy.

Regret matching: play each action in proportion to its POSITIVE regret.
Actions you'd regret not playing get played more. Actions with zero or
negative regret (they did worse than what you did) aren't played. If no
action has positive regret, there's nothing to go on, so play uniformly.

Why the AVERAGE strategy matters: the current strategy keeps chasing whatever
looked best last time and can swing back and forth forever. The average of
all those strategies is what converges to a Nash equilibrium. That's the
strategy you report and evaluate at the end.

Coming from C++
---------------
- `{a: 0.0 for a in actions}` is a dict comprehension: it builds a map with
  one entry per action, like a loop doing `m[a] = 0.0`.
- `for action, regret in self.regret_sum.items():` loops over key/value
  pairs, like `for (auto& [action, regret] : m)`.
- `sum(d.values())` adds up every value; `max(x, 0.0)` clips at zero.
- Return a NEW dict. Returning `self.regret_sum` itself would hand the caller
  a reference they could accidentally modify (Python passes object
  references around, roughly like shared pointers).
"""


class InfoSetNode:
    """The regret and strategy totals for one information set."""

    def __init__(self, actions: list[str]) -> None:
        self.actions = list(actions)
        self.regret_sum = {a: 0.0 for a in actions}
        self.strategy_sum = {a: 0.0 for a in actions}

    def current_strategy(self) -> dict[str, float]:
        """This iteration's strategy, by regret matching.

        TODO:
        - Take the positive part of each action's regret: max(regret, 0).
        - If those add up to more than 0, each action's probability is its
          positive regret divided by the total.
        - Otherwise return the uniform strategy (1 / number of actions each).

        Example: regrets {"p": -2, "b": 4} -> {"p": 0.0, "b": 1.0}
        """
        raise NotImplementedError

    def accumulate_strategy(self, strategy: dict[str, float], weight: float) -> None:
        """Add `weight * strategy[a]` to strategy_sum[a] for every action.

        The trainer calls this every time it uses this information set, with
        `weight` = how likely this player's own choices were to get here.
        (Spots you rarely reach shouldn't count as much in your average.)
        """
        raise NotImplementedError

    def average_strategy(self) -> dict[str, float]:
        """strategy_sum normalized so it adds up to 1.

        TODO: divide each entry by the total. If the total is 0 (the node has
        never been reached), return the uniform strategy instead.
        """
        raise NotImplementedError
