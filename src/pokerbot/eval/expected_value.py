"""How many chips a strategy wins on average.

STEP 5 of LEARNING.md. Fill in `expected_value`.
Tests: .venv/bin/pytest tests/test_step5_expected_value.py -v

During training, the game value you saw was a running average of what the
CURRENT strategies were worth. This function measures one fixed strategy
exactly, by walking the whole game tree once: no learning, no regrets, just
"if both players play this strategy, what happens on average?"

Run on the average strategy CFR learned, the answer should be close to -1/18
for player 0.

This works for any `Game`, not just Kuhn.
"""

from pokerbot.games.base import Game, Strategy


def expected_value(game: Game, strategy: Strategy, player: int = 0) -> float:
    """The expected utility for `player` when both players follow `strategy`.

    `strategy` maps infoset key -> {action: probability}, covering BOTH
    players' information sets (a "strategy profile"). If a key is missing,
    treat that information set as uniform over its legal actions.

    TODO: write a recursive helper (a function defined inside this one is
    fine, or a separate one at module level) that, given a state, returns:
    - terminal:  utility(state, player)
    - chance:    sum of prob * value(next_state) over chance_outcomes
    - decision:  look up the acting player's probabilities with infoset_key
                 (uniform if missing), and return
                 sum of probability[a] * value(next_state(state, a))
    then call it on game.initial_state().

    Python hint: `strategy.get(key)` returns None instead of raising if the
    key is missing (unlike `strategy[key]`).
    """
    raise NotImplementedError


def _uniform(actions: list[str]) -> dict[str, float]:
    """Equal probability for every action. Provided as a helper; use it if you like."""
    return {a: 1.0 / len(actions) for a in actions}

