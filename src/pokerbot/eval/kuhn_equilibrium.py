"""The known solution of Kuhn poker, for checking what CFR learns.

Tests: .venv/bin/pytest tests/test_kuhn_equilibrium_checker.py -v

Kuhn poker doesn't have just one equilibrium. It has a whole family of them,
controlled by one number, alpha, anywhere from 0 to 1/3:

    Player 0 (acts first)               Player 1
    J:   bet alpha (bluff)              Jp: bet 1/3 (bluff)    Jb: fold always
    Q:   check always                   Qp: check always       Qb: call 1/3
    K:   bet 3 * alpha                  Kp: bet always         Kb: call always
    Jpb: fold always
    Qpb: call alpha + 1/3
    Kpb: call always

Every member of the family is worth -1/18 to player 0: the player who acts
first loses about 5.6 chips per 100 hands with perfect play.

So when this solver lands on alpha = 0.21 and a tutorial shows alpha = 0.1,
both can be right. The checker reads alpha from the strategy's own Jack bluff
rate and checks everything else against it.
"""

from pokerbot.games.base import Strategy

KUHN_GAME_VALUE = -1 / 18
MAX_ALPHA = 1 / 3


def _bet_probabilities(alpha: float) -> dict[str, float]:
    """The probability of "b" (bet/call) at each information set."""
    return {
        "J": alpha,
        "Q": 0.0,
        "K": 3 * alpha,
        "Jpb": 0.0,
        "Qpb": alpha + 1 / 3,
        "Kpb": 1.0,
        "Jp": 1 / 3,
        "Qp": 0.0,
        "Kp": 1.0,
        "Jb": 0.0,
        "Qb": 1 / 3,
        "Kb": 1.0,
    }


def kuhn_equilibrium_strategy(alpha: float) -> Strategy:
    """The exact equilibrium strategy for a given alpha (all 12 information sets)."""
    return {key: {"p": 1.0 - bet, "b": bet} for key, bet in _bet_probabilities(alpha).items()}


def kuhn_key_rates(strategy: Strategy) -> tuple[float, float]:
    """(player 0's Jack bluff rate, player 0's King bet rate).

    At equilibrium the King bet rate is 3 times the Jack bluff rate.
    """
    return strategy["J"]["b"], strategy["K"]["b"]


def check_kuhn_equilibrium(strategy: Strategy, tol: float = 0.05) -> list[str]:
    """Compare a strategy with the equilibrium family.

    alpha is taken from the strategy's own Jack bluff rate, capped at 1/3 (the
    largest alpha any equilibrium has). Returns one message per problem; an
    empty list means the strategy matches the known equilibrium to within
    `tol` at every information set.
    """
    problems = []
    alpha = strategy.get("J", {}).get("b", 0.0)
    if alpha > MAX_ALPHA + tol:
        problems.append(
            f"alpha (Jack bluff rate) is {alpha:.3f}; equilibrium needs 0 <= alpha <= 1/3"
        )
    # Without the cap, an alpha just over 1/3 would expect the King to bet
    # 3 * alpha > 1 of the time, which isn't a probability.
    for key, expected in _bet_probabilities(min(alpha, MAX_ALPHA)).items():
        if key not in strategy:
            problems.append(f"{key}: missing from the strategy")
            continue
        actual = strategy[key].get("b", 0.0)
        if abs(actual - expected) > tol:
            problems.append(f"{key}: bets {actual:.3f}, expected {expected:.3f}")
    return problems
