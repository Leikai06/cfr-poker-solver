"""How many chips a strategy wins on average.

Tests: .venv/bin/pytest tests/test_step5_expected_value.py -v

This function measures one fixed strategy exactly, by walking the whole game
tree once: no learning, no regrets, just "if both players play this strategy,
what happens on average?"

The "game value" column of the training table comes from here: it is the exact
value of the average strategy so far, and it should get close to -1/18 for
player 0. `CFRTrainer.train` returns something different: a running average of
what the CURRENT strategies were worth while they were still changing.

This works for any `Game`, not just Kuhn.
"""

from typing import Any

from pokerbot.games.base import Game, Strategy


def expected_value(game: Game, strategy: Strategy, player: int = 0) -> float:
    """The expected utility for `player` when both players follow `strategy`.

    `strategy` maps infoset key -> {action: probability}, covering BOTH
    players' information sets (a "strategy profile"). If a key is missing,
    treat that information set as uniform over its legal actions.

    How it works: a recursive helper `value(state)` walks the whole game tree
    once and returns the expected utility for `player` from that state:
    - terminal:  utility(state, player)
    - chance:    sum of prob * value(next_state) over chance_outcomes
    - decision:  look up the acting player's probabilities with infoset_key
                 (uniform if missing, via `action_probabilities`), and return
                 sum of probability[a] * value(next_state(state, a))
    It is called once on game.initial_state().

    Coming from C++: a function defined inside another function (`value`
    below) can read the outer function's variables, like a C++ lambda that
    captures by reference.
    """

    def value(state: Any) -> float:
        if game.is_terminal(state):
            return game.utility(state, player)
        if game.is_chance_node(state):
            return sum(
                prob * value(game.next_state(state, outcome))
                for outcome, prob in game.chance_outcomes(state)
            )
        probs = action_probabilities(game, strategy, state)
        return sum(
            probs[action] * value(game.next_state(state, action))
            for action in game.legal_actions(state)
        )

    return value(game.initial_state())


def action_probabilities(game: Game, strategy: Strategy, state: Any) -> dict[str, float]:
    """The acting player's action probabilities at `state`.

    Looks the information set up in `strategy`. A missing key means "play
    uniformly over the legal actions". Shared with exploitability.py so the
    rule lives in one place.

    Python hint: `strategy.get(key)` returns None instead of raising if the
    key is missing (unlike `strategy[key]`).
    """
    probs = strategy.get(game.infoset_key(state))
    if probs is not None:
        return probs
    actions = game.legal_actions(state)
    return {a: 1.0 / len(actions) for a in actions}
