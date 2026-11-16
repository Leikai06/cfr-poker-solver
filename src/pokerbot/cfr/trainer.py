"""Vanilla CFR: walk the whole game tree, update regrets, repeat.

STEPS 3 and 4 of LEARNING.md.
Step 3 (the recursion):  get_node, cfr
    Tests: .venv/bin/pytest tests/test_step3_cfr_recursion.py -v
Step 4 (the loop):       train_iteration, train, average_strategy
    Tests: .venv/bin/pytest tests/test_step4_training.py -v

Key ideas
---------
Reach probability
    reach[i] is the probability that player i's OWN choices lead to the
    current state. It starts at 1.0 and gets multiplied by the probability
    of every action player i takes on the way down. (Player i's reach only
    changes on player i's moves.)

Counterfactual reach
    When CFR updates player i's regrets at a state, it weights them by how
    likely everyone ELSE was to bring the game here: the opponent's reach
    times the chance probability (the deal). "Counterfactual" because it
    asks: if player i had played to get here on purpose, how much would each
    action have been worth?

Why it returns a value for each player
    `cfr` returns (value for player 0, value for player 1) under the current
    strategies. Kuhn is zero-sum, so the two are always opposites, but
    returning both keeps the code symmetric and avoids sign mistakes.

Simultaneous updates
    In one pass down the tree, both players' regrets get updated: at each
    decision node, the player to act gets their regrets updated. (Another
    common version alternates players each iteration; you can try it later.)

Coming from C++
---------------
- Tuples are immutable. To change one entry of `reach`, build a new tuple:
      new_reach = (reach[0] * p, reach[1]) if i == 0 else (reach[0], reach[1] * p)
  or turn it into a list, change it, and convert back.
- `d.setdefault(key, value)` returns d[key] if it exists; otherwise it stores
  `value` and returns it. (Note that `value` is computed either way.)
- `Callable[[int, float], None] | None = None` means "a function taking an
  int and a float and returning nothing, or None". `None` is Python's null.
  Test for it with `if callback is not None:`.
- `range(1, n + 1)` counts 1, 2, ..., n.
"""

from typing import Any, Callable

from pokerbot.cfr.infoset import InfoSetNode
from pokerbot.games.base import Game, Strategy


class CFRTrainer:
    def __init__(self, game: Game) -> None:
        self.game = game
        # Every information set seen so far, by key (e.g. "Kb").
        self.nodes: dict[str, InfoSetNode] = {}
        # The strategy each information set uses during the CURRENT iteration.
        # Filled in the first time a key is visited in an iteration, then
        # reused, so a key's strategy can't change partway through a pass.
        self.iteration_strategies: dict[str, dict[str, float]] = {}

    def get_node(self, key: str, actions: list[str]) -> InfoSetNode:
        """The InfoSetNode for `key`, creating it on first use.

        TODO: if `key` isn't in self.nodes yet, store a new InfoSetNode(actions)
        there. Either way, return self.nodes[key].
        """
        raise NotImplementedError

    def cfr(
        self, state: Any, reach: tuple[float, float], chance_reach: float
    ) -> tuple[float, float]:
        """One CFR pass below `state`. Returns (value for player 0, value for player 1).

        reach:        (player 0's reach, player 1's reach) to this state.
        chance_reach: the probability of the chance events (deals) so far.

        TODO, by kind of state:

        Terminal (hand is over):
            return (utility for player 0, utility for player 1).

        Chance node (cards being dealt):
            for each (outcome, prob) in chance_outcomes:
                recurse on next_state(state, outcome),
                with chance_reach * prob as the new chance reach;
            return the prob-weighted sum of the child values (for each player).

        Decision node:
            i = current player; key = infoset_key; actions = legal_actions
            node = self.get_node(key, actions)
            strategy = self.iteration_strategies.setdefault(key, node.current_strategy())
                # Frozen for this iteration. In Kuhn every information set is
                # reached in two different deals, so it's visited twice per
                # pass, and its strategy must not change between those visits.

            for each action a:
                child_reach = reach, with player i's entry multiplied by strategy[a]
                child_value[a] = cfr(next_state(state, a), child_reach, chance_reach)

            node_value = sum over a of strategy[a] * child_value[a]   (for each player)

            cf_reach = reach[opponent] * chance_reach   # opponent = 1 - i
            for each action a:
                node.regret_sum[a] += cf_reach * (child_value[a][i] - node_value[i])
            node.accumulate_strategy(strategy, reach[i])

            return node_value
        """
        raise NotImplementedError

    def train_iteration(self) -> tuple[float, float]:
        """One full pass of CFR over every deal.

        TODO: empty self.iteration_strategies (a new iteration means fresh
        strategies), then run cfr from the initial state with both players'
        reach = 1.0 and chance reach = 1.0, and return its result.
        """
        raise NotImplementedError

    def train(
        self,
        iterations: int,
        callback: Callable[[int, float], None] | None = None,
        every: int = 1,
    ) -> float:
        """Run `iterations` iterations. Returns the running average game value.

        TODO:
        - For t = 1, 2, ..., iterations: run train_iteration() and keep a
          running total of player 0's value.
        - The running average after t iterations is total / t. (It heads
          toward the game value, -1/18 for Kuhn, as training goes on.)
        - If a callback was given, call callback(t, running_average) whenever
          t is a multiple of `every`, AND on the very last iteration (so the
          final result is always reported).
        - Return the final running average.
        """
        raise NotImplementedError

    def average_strategy(self) -> Strategy:
        """The average strategy for every information set seen so far.

        TODO: a dict mapping each key in self.nodes to that node's
        average_strategy(). This is the strategy that approaches equilibrium.
        """
        raise NotImplementedError
