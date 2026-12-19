"""Train CFR and CFR+ on Leduc poker, side by side, and compare them.

Prints the exploitability of both average strategies while they train, then
each solver's game value and guaranteed range, and saves a chart.

Why it counts passes
    CFR walks the whole game tree once per iteration. CFR+ does it twice, once
    for each player. So after the same number of iterations, CFR+ has done
    twice the work. To keep it fair, CFR gets twice as many iterations, and
    the table and the chart count passes over the tree instead.

    .venv/bin/python -m pokerbot.train_compare
    .venv/bin/python -m pokerbot.train_compare --iterations 100 --every 10 --out output

Tests: .venv/bin/pytest tests/test_train_compare.py -v
"""

from dataclasses import dataclass
from pathlib import Path

from pokerbot.cfr.plus import CFRPlusTrainer
from pokerbot.cfr.trainer import CFRTrainer
from pokerbot.cli import parse_args, prepare_chart_folder, print_save_error
from pokerbot.eval.expected_value import expected_value
from pokerbot.eval.exploitability import exploitability
from pokerbot.games.leduc import LeducPoker
from pokerbot.report import describe_not_implemented, draw_exploitability, open_chart, save_chart
from pokerbot.train_leduc import LEDUC_GAME_VALUE, guaranteed_range

DESCRIPTION = (
    "Train CFR and CFR+ on Leduc poker and compare them. --iterations and --every count"
    " CFR+ iterations. CFR gets twice as many, because a CFR+ iteration is two passes over"
    " the game tree and a CFR iteration is one. So both do the same number of passes."
)

HEADER = f"{'passes':>8}  {'CFR exploit':>11}  {'CFR+ exploit':>12}  {'times lower':>11}"


@dataclass
class ComparisonRow:
    """Both solvers' exploitability after the same number of passes over the tree."""

    passes: int
    cfr: float
    cfr_plus: float


def times_lower(cfr: float, cfr_plus: float) -> str:
    """How many times lower CFR+'s exploitability is than CFR's, like "3.0x".

    Below 1 (CFR+ is behind) it has two decimals, like "0.97x", and is at most
    "0.99x". Rounded to "1.0x", it would look like a tie.

    "-" if CFR+'s number is so small that the table shows it as 0.00000.
    Dividing by it would crash, or give a huge number that means nothing.
    """
    if cfr_plus < 0.000005:
        return "-"
    ratio = cfr / cfr_plus
    if ratio < 1:
        return f"{min(ratio, 0.99):.2f}x"
    return f"{ratio:.1f}x"


def print_row(row: ComparisonRow) -> None:
    print(
        f"{row.passes:>8}  {row.cfr:>11.5f}  {row.cfr_plus:>12.5f}  "
        f"{times_lower(row.cfr, row.cfr_plus):>11}",
        flush=True,  # show the row now, not when training ends
    )


def save_comparison_chart(rows: list[ComparisonRow], path: Path) -> Path:
    """Save a PNG with one exploitability line per solver, against passes."""
    figure, [ax] = open_chart(panels=1, height=5)
    passes = [row.passes for row in rows]
    draw_exploitability(ax, passes, [row.cfr for row in rows], label="CFR")
    draw_exploitability(ax, passes, [row.cfr_plus for row in rows], label="CFR+")
    ax.set_title("CFR and CFR+ on Leduc (lower is better, 0 = equilibrium)")
    ax.set_xlabel("passes over the game tree")
    ax.set_ylabel("exploitability (chips per hand, log scale)")
    ax.grid(alpha=0.3)
    ax.legend()
    return save_chart(figure, path)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv, DESCRIPTION, iterations=800, every=80)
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
    """Train both solvers and report. `iterations` and `every` count CFR+ iterations."""
    game = LeducPoker()
    cfr = CFRTrainer(game)
    cfr_plus = CFRPlusTrainer(game)

    print(f"Both solvers do the same number of passes over the game tree: {2 * iterations}.")
    word = "iteration" if iterations == 1 else "iterations"
    print(f"  CFR+: {iterations} {word} of CFR+, 2 passes each (one per player)")
    print(f"  CFR:  {2 * iterations} iterations of CFR, 1 pass each")
    print("exploit = exploitability of the average strategy, in chips per hand (0 = equilibrium)")
    print(
        "times lower = CFR's exploitability divided by CFR+'s"
        " (below 1x means CFR+ is still behind, which can happen early on)"
    )
    print()
    print(HEADER)
    print("-" * len(HEADER))

    # Both solvers take turns training a little, so each row can show both.
    # Calling train again carries on from where the last call stopped.
    rows = []
    done = 0  # CFR+ iterations so far
    while done < iterations:
        step = min(every, iterations - done)  # the last step may be shorter
        cfr_plus.train(step)
        cfr.train(2 * step)
        done += step
        row = ComparisonRow(
            2 * done,
            exploitability(game, cfr.average_strategy()),
            exploitability(game, cfr_plus.average_strategy()),
        )
        rows.append(row)
        print_row(row)

    print()
    print(f"Known value for player 0: {LEDUC_GAME_VALUE:.5f} chips per hand")
    print(
        "value = what player 0 wins per hand, on average, when both players use"
        " that solver's average strategy"
    )
    for name, trainer in [("CFR", cfr), ("CFR+", cfr_plus)]:
        strategy = trainer.average_strategy()
        value = expected_value(game, strategy)
        low, high = guaranteed_range(game, strategy)
        print(f"{name + ':':<5} value {value:.5f}, guaranteed range {low:.5f} to {high:.5f}")
    print("The true value must be inside both ranges. A narrower range says more about it.")
    print(
        "  Why: against any opponent, player 0's strategy averages at least the low end,"
        " and player 1's strategy gives up at most the high end."
    )

    chart = out / "leduc_comparison.png"
    try:
        save_comparison_chart(rows, chart)
    except OSError as exc:  # e.g. the disk filled up during training
        print_save_error(chart, exc)
        return 1
    print(f"Chart saved to {chart}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
