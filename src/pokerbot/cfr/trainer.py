"""Vanilla CFR: walk the whole game tree, update regrets, repeat.

The recursion:  get_node, cfr
    Tests: .venv/bin/pytest tests/test_step3_cfr_recursion.py -v
The loop:       train_iteration, train, average_strategy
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
    common version makes the players take turns; you can try it later.
    test_both_players_update_in_the_same_pass in test_step4_training.py
    fails if the players take turns here, so try that in a copy or a
    subclass rather than editing this class.)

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
        # How many iterations this trainer has started, counting every call to
        # train and every direct call to train_iteration. While iteration t
        # runs, this is t. It is never reset.
        self.iterations_done = 0

    def get_node(self, key: str, actions: list[str]) -> InfoSetNode:
        """The InfoSetNode for `key`, creating it on first use.

        If `key` isn't in self.nodes yet, a new InfoSetNode(actions) is stored
        there. Either way, self.nodes[key] is returned.
        """
        if key not in self.nodes:
            self.nodes[key] = InfoSetNode(actions)
        return self.nodes[key]

    def cfr(
        self, state: Any, reach: tuple[float, float], chance_reach: float
    ) -> tuple[float, float]:
        """One CFR pass below `state`. Returns (value for player 0, value for player 1).

        reach:        (player 0's reach, player 1's reach) to this state.
        chance_reach: the probability of the chance events (deals) so far.

        By kind of state:

        Terminal (hand is over):
            returns (utility for player 0, utility for player 1).

        Chance node (cards being dealt):
            recurses on every outcome with chance_reach * prob as the new
            chance reach, and returns the prob-weighted sum of the child
            values (for each player).

        Decision node:
            Looks up the node for this information set and its strategy for
            this iteration (frozen the first time the key is visited; in Kuhn
            every information set is reached in two different deals, so it is
            visited twice per pass, and its strategy must not change between
            visits).
            Recurses on each action with the acting player's reach multiplied
            by that action's probability. The node's value is the
            strategy-weighted sum of the child values. Each action's regret
            grows by cf_reach * (child_value[a][i] - node_value[i]), where
            cf_reach = reach[opponent] * chance_reach. Finally the strategy
            is added to the node's strategy_sum, weighted by the acting
            player's own reach, and node_value is returned.
        """
        game = self.game
        if game.is_terminal(state):
            return (game.utility(state, 0), game.utility(state, 1))

        if game.is_chance_node(state):
            total0 = 0.0
            total1 = 0.0
            for outcome, prob in game.chance_outcomes(state):
                v0, v1 = self.cfr(
                    game.next_state(state, outcome), reach, chance_reach * prob
                )
                total0 += prob * v0
                total1 += prob * v1
            return (total0, total1)

        i = game.current_player(state)
        actions = game.legal_actions(state)
        key = game.infoset_key(state)
        node = self.get_node(key, actions)
        strategy = self.iteration_strategies.setdefault(key, node.current_strategy())

        child_value = {}
        for a in actions:
            if i == 0:
                child_reach = (reach[0] * strategy[a], reach[1])
            else:
                child_reach = (reach[0], reach[1] * strategy[a])
            child_value[a] = self.cfr(game.next_state(state, a), child_reach, chance_reach)

        node_value = (
            sum(strategy[a] * child_value[a][0] for a in actions),
            sum(strategy[a] * child_value[a][1] for a in actions),
        )

        cf_reach = reach[1 - i] * chance_reach
        for a in actions:
            node.regret_sum[a] += cf_reach * (child_value[a][i] - node_value[i])
        node.accumulate_strategy(strategy, reach[i])

        return node_value

    def train_iteration(self) -> tuple[float, float]:
        """One full pass of CFR over every deal.

        Adds 1 to self.iterations_done and empties self.iteration_strategies
        (a new iteration means fresh strategies), then runs cfr from the
        initial state with both players' reach = 1.0 and chance reach = 1.0,
        and returns its result.
        """
        self.iterations_done += 1
        self.iteration_strategies.clear()
        return self.cfr(self.game.initial_state(), (1.0, 1.0), 1.0)

    def train(
        self,
        iterations: int,
        callback: Callable[[int, float], None] | None = None,
        every: int = 1,
    ) -> float:
        """Run `iterations` iterations. Returns the running average game value.

        For t = 1, 2, ..., iterations it runs train_iteration() and keeps a
        running total of player 0's value. The running average after t
        iterations is total / t. (It heads toward the game value, -1/18 for
        Kuhn, as training goes on.) If a callback was given, it is called as
        callback(t, running_average) whenever t is a multiple of `every`, and
        on the very last iteration, so the final result is always reported.
        `every` must be at least 1. Returns the final running average. With 0
        iterations it returns 0.0, which only means that no training happened;
        it is not a game value.

        Calling train again keeps the regrets and strategy totals and trains
        further, but t, the running average and the callback's numbers start
        over: they cover this call only. self.iterations_done counts across
        all calls.
        """
        total = 0.0
        average = 0.0
        for t in range(1, iterations + 1):
            value0, _ = self.train_iteration()
            total += value0
            average = total / t
            if callback is not None and (t % every == 0 or t == iterations):
                callback(t, average)
        return average

    def average_strategy(self) -> Strategy:
        """The average strategy for every information set seen so far.

        A dict mapping each key in self.nodes to that node's
        average_strategy(). This is the strategy that approaches equilibrium.
        """
        return {key: node.average_strategy() for key, node in self.nodes.items()}
