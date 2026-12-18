"""Train CFR on Kuhn poker and watch it learn.

Prints a progress table (exact game value, key betting rates, exploitability),
then the final average strategy and how it compares with the known solution,
and saves a chart.

If expected_value or exploitability is ever left open as an exercise, training
still runs: the table falls back to the running average value, or shows "-".

    .venv/bin/python -m pokerbot.train_kuhn
    .venv/bin/python -m pokerbot.train_kuhn --iterations 50000 --every 5000 --out output
"""

import argparse
from pathlib import Path

from pokerbot.cfr.trainer import CFRTrainer
from pokerbot.eval.expected_value import expected_value
from pokerbot.eval.exploitability import exploitability
from pokerbot.eval.kuhn_equilibrium import KUHN_GAME_VALUE, check_kuhn_equilibrium, kuhn_key_rates
from pokerbot.games.kuhn import KuhnPoker
from pokerbot.report import ProgressReport, ProgressRow, describe_not_implemented

KEY_ORDER = ["J", "Q", "K", "Jpb", "Qpb", "Kpb", "Jp", "Qp", "Kp", "Jb", "Qb", "Kb"]


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CFR on Kuhn poker.")
    parser.add_argument("--iterations", type=positive_int, default=10_000)
    parser.add_argument("--every", type=positive_int, default=1_000, help="print a row every N iterations")
    parser.add_argument("--out", default="output", help="folder for the chart")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        return run(args.iterations, args.every, Path(args.out))
    except NotImplementedError as exc:
        print(describe_not_implemented(exc))
        return 1


def run(iterations: int, every: int, out: Path) -> int:
    game = KuhnPoker()
    trainer = CFRTrainer(game)
    report = ProgressReport()

    def on_progress(iteration: int, running_value: float) -> None:
        strategy = trainer.average_strategy()
        try:
            game_value = expected_value(game, strategy)
        except NotImplementedError:
            game_value = running_value  # expected_value is an open exercise
        try:
            exploit = exploitability(game, strategy)
        except NotImplementedError:
            exploit = None  # exploitability is an open exercise
        jack_bluff, king_bet = kuhn_key_rates(strategy)
        report.add(ProgressRow(iteration, game_value, jack_bluff, king_bet, exploit))

    trainer.train(iterations, on_progress, every)

    strategy = trainer.average_strategy()
    print()
    print("Final average strategy (probability of each action):")
    print(f"  {'infoset':>7}  {'pass':>6}  {'bet':>6}")
    for key in KEY_ORDER:
        if key in strategy:
            print(f"  {key:>7}  {strategy[key]['p']:6.3f}  {strategy[key]['b']:6.3f}")
    print()
    print(f"Target game value for player 0: {KUHN_GAME_VALUE:.4f} (-1/18)")
    problems = check_kuhn_equilibrium(strategy)
    if problems:
        print("Not (yet) matching the known equilibrium:")
        for problem in problems:
            print(f"  - {problem}")
    else:
        print(f"Matches the known equilibrium (alpha = {strategy['J']['b']:.3f}).")

    chart = report.save_charts(out / "kuhn_training.png")
    print(f"Charts saved to {chart}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
