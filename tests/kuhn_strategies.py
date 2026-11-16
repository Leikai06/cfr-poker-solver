"""Sample Kuhn strategies shared by the step 5-6 tests."""

import random

PLAYER_KEYS = {
    0: ["J", "Q", "K", "Jpb", "Qpb", "Kpb"],
    1: ["Jp", "Qp", "Kp", "Jb", "Qb", "Kb"],
}
ALL_KEYS = PLAYER_KEYS[0] + PLAYER_KEYS[1]


def uniform():
    """An empty strategy: every information set defaults to 50/50."""
    return {}


def always_bet():
    return {key: {"p": 0.0, "b": 1.0} for key in ALL_KEYS}


def bet_then_never_call():
    """Player 0 always bets first; player 1 bets after a check but never calls.

    Player 0's checking branches are never reached by player 0's own play,
    which is exactly where a best response has to ignore its own strategy.
    """
    strategy = {}
    for card in "JQK":
        strategy[card] = {"p": 0.0, "b": 1.0}
        strategy[card + "p"] = {"p": 0.0, "b": 1.0}
        strategy[card + "b"] = {"p": 1.0, "b": 0.0}
    return strategy


def random_strategy(seed):
    rng = random.Random(seed)
    strategy = {}
    for key in ALL_KEYS:
        bet = rng.random()
        strategy[key] = {"p": 1.0 - bet, "b": bet}
    return strategy
