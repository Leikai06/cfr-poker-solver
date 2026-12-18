"""Train CFR on Leduc poker and watch it learn.

Prints a progress table (exact game value and exploitability of the average
strategy so far), then the round 1 strategy and two checks on the game value,
and saves a chart. The CFR and evaluation code is the same as for Kuhn.

    .venv/bin/python -m pokerbot.train_leduc
    .venv/bin/python -m pokerbot.train_leduc --iterations 200 --every 20 --out output

Tests: .venv/bin/pytest tests/test_leduc_training.py tests/test_train_leduc.py -v
"""

from pathlib import Path

from pokerbot.cfr.trainer import CFRTrainer
from pokerbot.cli import parse_args, prepare_chart_folder, print_save_error
from pokerbot.eval.expected_value import expected_value
from pokerbot.eval.exploitability import best_response_value, exploitability
from pokerbot.games.base import Game, Strategy
from pokerbot.games.leduc import LeducPoker
from pokerbot.leduc_report import LeducProgressReport, LeducProgressRow, print_round_one_strategy
from pokerbot.report import describe_not_implemented

# What player 0 wins per hand, on average, when both players play perfectly.
# Not computed by this project: it comes from a separate exact method (a linear
# program, with its own copy of the rules), and agrees with the published
# -0.0856 (arXiv 2605.09150).
LEDUC_GAME_VALUE = -0.085606424


def guaranteed_range(game: Game, strategy: Strategy) -> tuple[float, float]:
    """(low, high): the true game value for player 0 is always between these.

    `strategy` covers both players, and it can be any strategy, good or bad:

    - low:  what player 0's half still wins against the opponent who does best
            against it. Player 0 can be sure of this much just by playing it,
            so perfect play is worth at least this much to player 0. It is
            minus player 1's best-response value, because what player 1 wins,
            player 0 loses.
    - high: the most player 0 can win against player 1's half. Player 1 can
            hold player 0 to this just by playing it, so perfect play is worth
            at most this much to player 0.

    So the range needs no known answer to compare with. Its width is twice the
    exploitability, so it closes in on the true value as training goes on.
    """
    low = -best_response_value(game, strategy, 1)
    high = best_response_value(game, strategy, 0)
    return low, high


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv, "Train CFR on Leduc poker.", iterations=2_000, every=200)
    out = Path(args.out)
    try:
        prepare_chart_folder(out)
    except OSError as exc:
        print_save_error(out, exc)
        return 1
    try:
        return run(args.iterations, args.every, out)
    except NotImplementedError as exc:  # an earlier step is open as an exercise
        print(describe_not_implemented(exc))
        return 1


def run(iterations: int, every: int, out: Path) -> int:
    game = LeducPoker()
    trainer = CFRTrainer(game)
    report = LeducProgressReport()

    def on_progress(iteration: int, running_value: float) -> None:
        strategy = trainer.average_strategy()
        report.add(
            LeducProgressRow(
                iteration, expected_value(game, strategy), exploitability(game, strategy)
            )
        )

    trainer.train(iterations, on_progress, every)

    strategy = trainer.average_strategy()
    print()
    print_round_one_strategy(strategy)
    print()
    low, high = guaranteed_range(game, strategy)
    print(f"Known value for player 0:  {LEDUC_GAME_VALUE:.4f} chips per hand")
    print(f"Solver's value:            {expected_value(game, strategy):.4f}")
    print(f"Guaranteed range:          {low:.4f} to {high:.4f} (the true value must be in here)")
    print(
        "  Why: against any opponent, player 0's strategy averages at least the low end,"
        " and player 1's strategy gives up at most the high end."
    )

    chart = out / "leduc_training.png"
    try:
        report.save_charts(chart, LEDUC_GAME_VALUE)
    except OSError as exc:  # e.g. the disk filled up during training
        print_save_error(chart, exc)
        return 1
    print(f"Chart saved to {chart}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
