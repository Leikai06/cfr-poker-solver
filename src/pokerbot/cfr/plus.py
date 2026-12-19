"""CFR+: three small changes to CFR that make it learn much faster.

Best read side by side with trainer.py. The recursion, cfr_plus, has the same
shape and order as `cfr` there, so the differences stand out.

Tests: .venv/bin/pytest tests/test_cfr_plus.py -v

The three changes
-----------------
1. Negative regret totals go back to 0 (reset_negative_regrets)
    While some other action has a positive regret, regret matching plays an
    action with a regret of -50 exactly as often as one with 0: never. But in
    plain CFR the first one has to earn back 50 before it is played again,
    even if it is the right choice by now. Reset to 0, it can come back as
    soon as it starts doing well.

    The reset waits until the pass over the tree is finished. An information
    set is visited several times per pass, once for each hand the opponent
    can hold, and what counts is the sum over all of them. Resetting in
    between would throw away some of the bad news before the good news is
    added, and make the action look better than it is.

2. Later iterations count more (the weight in cfr_plus)
    What iteration t adds to strategy_sum is multiplied by t. The first
    strategies are close to guesses, and in plain CFR they count as much as
    the latest ones. Here iteration 100 counts 100 times as much as
    iteration 1, so the early ones soon stop mattering.

    This depends on change 1: it only pays off if later strategies are better
    than earlier ones. Without the reset, it made the result on Leduc worse.
    The likely reason is that the current strategy then keeps swinging, and
    this leans on the latest swings. With the reset it swings much less.

3. The players take turns (train_iteration)
    One iteration is two passes over the tree. The first updates only player
    0's totals, the second only player 1's. So player 1 already answers player
    0's new strategy, and not the one from before. It also means that one
    iteration is twice the work of a plain CFR iteration. To compare the two
    fairly, count passes.

What stays the same: how regrets turn into a strategy, how a regret is
calculated, and that the AVERAGE strategy is the one to use at the end.

Coming from C++
---------------
- `class CFRPlusTrainer(CFRTrainer)` is public inheritance. Every method is
  virtual in Python, so when the inherited `train` calls
  self.train_iteration(), it gets the version in this file.
"""

from typing import Any

from pokerbot.cfr.infoset import InfoSetNode
from pokerbot.cfr.trainer import CFRTrainer


def reset_negative_regrets(node: InfoSetNode) -> None:
    """Set every negative entry of node.regret_sum to 0.0. The others don't change.

    Example: regrets {"p": -2.0, "b": 4.0} -> {"p": 0.0, "b": 4.0}
    """
    for a in node.actions:
        if node.regret_sum[a] < 0:
            node.regret_sum[a] = 0.0


class CFRPlusTrainer(CFRTrainer):
    """Trains with CFR+. Used just like CFRTrainer: train, then average_strategy.

    get_node, train and average_strategy are inherited unchanged. So is `cfr`,
    but nothing here uses it. Don't call it on this class: it would do a plain
    CFR pass, which updates both players, doesn't multiply by t, and leaves
    negative regrets behind.

    For the game value, use expected_value with average_strategy(), and not the
    running average that train returns, which lags far behind. On Leduc it is
    -0.0740 after 500 iterations, while the average strategy's value is
    already -0.0856, the known value. There are two reasons: the early
    iterations count as much as the late ones in it, and it only sees player
    1's passes, where player 0 has just updated and player 1 hasn't yet.
    """

    def cfr_plus(
        self, state: Any, reach: tuple[float, float], chance_reach: float, updating: int
    ) -> tuple[float, float]:
        """One pass below `state`. Returns (value for player 0, value for player 1).

        reach, chance_reach and the result mean the same as in CFRTrainer.cfr.
        updating: the player (0 or 1) whose totals this pass updates.

        Terminal and chance nodes work exactly as in `cfr`. At a decision node
        there are two differences, both after node_value is known:

        - If it's the other player's turn, nothing is updated. Their strategy
          still decides what happens, so the values are needed either way.
        - The strategy is added to strategy_sum with weight t x own reach
          instead of just own reach. t is self.iterations_done, which is the
          number of the iteration that is running.

        Regrets can go negative during the pass. train_pass resets them once
        the whole pass is done.
        """
        game = self.game
        if game.is_terminal(state):
            return (game.utility(state, 0), game.utility(state, 1))

        if game.is_chance_node(state):
            total0 = 0.0
            total1 = 0.0
            for outcome, prob in game.chance_outcomes(state):
                v0, v1 = self.cfr_plus(
                    game.next_state(state, outcome), reach, chance_reach * prob, updating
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
            child_value[a] = self.cfr_plus(
                game.next_state(state, a), child_reach, chance_reach, updating
            )

        node_value = (
            sum(strategy[a] * child_value[a][0] for a in actions),
            sum(strategy[a] * child_value[a][1] for a in actions),
        )

        if i == updating:  # different from cfr: only one player learns in this pass
            cf_reach = reach[1 - i] * chance_reach
            for a in actions:
                node.regret_sum[a] += cf_reach * (child_value[a][i] - node_value[i])
            # Different from cfr: iteration t counts t times.
            node.accumulate_strategy(strategy, self.iterations_done * reach[i])

        return node_value

    def train_pass(self, player: int) -> tuple[float, float]:
        """One pass over every deal that updates only `player`. Returns cfr_plus's result.

        Empties self.iteration_strategies first. Both players' strategies are
        then worked out again from the current regrets, including what the
        pass before this one just changed.

        The weight t is self.iterations_done, which this method only reads.
        train_iteration adds 1 to it before the first of its two passes.

        At the end, every negative regret is reset to 0. The loop goes over
        both players' nodes because a node doesn't know whose it is. That's
        harmless: the other player's negative regrets were already reset at
        the end of their own pass, and this pass didn't touch them.
        """
        self.iteration_strategies.clear()
        values = self.cfr_plus(self.game.initial_state(), (1.0, 1.0), 1.0, player)
        for node in self.nodes.values():
            reset_negative_regrets(node)
        return values

    def train_iteration(self) -> tuple[float, float]:
        """One iteration of CFR+: a pass for player 0, then a pass for player 1.

        Adds 1 to self.iterations_done (not 2: both passes belong to the same
        iteration, and get the same weight t). Returns the second pass's
        values, where player 0's new strategy plays against the strategy
        player 1 had before being updated.
        """
        self.iterations_done += 1
        self.train_pass(0)
        return self.train_pass(1)
