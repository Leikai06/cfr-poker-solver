"""The progress table printed during Kuhn training, and the charts saved after it.

The helpers at the top (open_chart, draw_game_value, draw_exploitability,
save_chart) work for any game, so leduc_report.py and train_compare.py use
them too.

Also turns a NotImplementedError into a message naming the unfinished function,
for when a later exercise leaves one open.

Tests: .venv/bin/pytest tests/test_report.py -v
"""

from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from pokerbot.eval.kuhn_equilibrium import KUHN_GAME_VALUE

HEADER = f"{'iter':>8}  {'game value':>10}  {'J bluff':>7}  {'K bet':>7}  {'K/J':>5}  {'exploit':>9}"


# A line needs two points to show up. The dots keep a one-row run visible.
# (`**DOTS` in a call passes each entry as a named argument: marker="o", ...)
DOTS = {"marker": "o", "markersize": 3}


def open_chart(panels: int, height: float):
    """A new figure with `panels` charts stacked above one shared x axis.

    Returns (figure, list of panels, top to bottom). The x axis is labeled
    "iteration". A caller that counts something else sets its own label.
    """
    import matplotlib

    matplotlib.use("Agg")  # draw to a file, no window needed
    import matplotlib.pyplot as plt

    # squeeze=False: always return rows of panels, even when there is only one.
    figure, grid = plt.subplots(panels, 1, figsize=(8, height), sharex=True, squeeze=False)
    axes = [row[0] for row in grid]
    axes[-1].set_xlabel("iteration")
    return figure, axes


def draw_game_value(
    ax, iterations: list[int], values: list[float], target: float, target_label: str
) -> None:
    """The game value over training, with a dashed line at the value it should reach."""
    ax.plot(iterations, values, label="game value (player 0)", **DOTS)
    ax.axhline(target, linestyle="--", color="gray", label=target_label)
    ax.set_ylabel("chips per hand")
    ax.set_title("Game value")
    ax.legend()


def draw_exploitability(
    ax, iterations: list[int], values: list[float], label: str | None = None
) -> None:
    """Exploitability over training, on a log scale. With no values, only the titles.

    `iterations` holds the x position of each value. Another measure of
    training works too: train_compare.py counts passes over the tree.
    `label` names the line in a legend, for a chart with more than one line.
    """
    if values:
        # A log scale can't show 0, so an exact 0 is drawn as a tiny number.
        drawn = [max(value, 1e-12) for value in values]
        ax.plot(iterations, drawn, label=label, **DOTS)
        ax.set_yscale("log")
    ax.set_ylabel("chips per hand")
    ax.set_title("Exploitability (lower is better, 0 = equilibrium)")


def save_chart(figure, path: Path) -> Path:
    """Write the figure to `path` as a PNG, creating its folder if needed."""
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)
    return path


@dataclass
class ProgressRow:
    iteration: int
    game_value: float
    jack_bluff: float
    king_bet: float
    exploitability: float | None


class ProgressReport:
    """Prints one table row per update and keeps the rows for the charts.

    `out` is where the rows go. With None, print uses standard output.
    """

    def __init__(self, out: TextIO | None = None) -> None:
        self.out = out
        self.rows: list[ProgressRow] = []

    def add(self, row: ProgressRow) -> None:
        if not self.rows:
            print(HEADER, file=self.out)
            print("-" * len(HEADER), file=self.out)
        self.rows.append(row)
        ratio = f"{row.king_bet / row.jack_bluff:5.2f}" if row.jack_bluff >= 1e-3 else f"{'-':>5}"
        exploit = f"{row.exploitability:9.5f}" if row.exploitability is not None else f"{'-':>9}"
        print(
            f"{row.iteration:>8}  {row.game_value:>10.5f}  {row.jack_bluff:>7.3f}  "
            f"{row.king_bet:>7.3f}  {ratio}  {exploit}",
            file=self.out,
            flush=True,
        )

    def save_charts(self, path: Path) -> Path:
        """Save a PNG with three panels: game value, key strategy rates, exploitability."""
        figure, (ax_value, ax_rates, ax_exploit) = open_chart(panels=3, height=10)
        iters = [r.iteration for r in self.rows]

        draw_game_value(
            ax_value, iters, [r.game_value for r in self.rows], KUHN_GAME_VALUE, "-1/18 (exact)"
        )

        jack = [r.jack_bluff for r in self.rows]
        ax_rates.plot(iters, jack, label="J bluff (alpha)", **DOTS)
        ax_rates.plot(iters, [r.king_bet for r in self.rows], label="K bet", **DOTS)
        ax_rates.plot(iters, [3 * j for j in jack], linestyle="--", label="3 x J bluff", **DOTS)
        ax_rates.set_ylabel("probability")
        ax_rates.set_title("Player 0 betting: at equilibrium, K bet = 3 x J bluff")
        ax_rates.legend()

        points = [(r.iteration, r.exploitability) for r in self.rows if r.exploitability is not None]
        draw_exploitability(ax_exploit, [p[0] for p in points], [p[1] for p in points])
        if not points:
            ax_exploit.text(
                0.5, 0.5, "exploitability: not implemented yet (step 6)",
                ha="center", va="center", transform=ax_exploit.transAxes,
            )

        return save_chart(figure, path)


# Which LEARNING.md step covers each function: by file, or by (file, function)
# where one file holds two steps.
STEPS = {
    "kuhn.py": 1,
    "infoset.py": 2,
    ("trainer.py", "get_node"): 3,
    ("trainer.py", "cfr"): 3,
    "trainer.py": 4,
    "expected_value.py": 5,
    "exploitability.py": 6,
    "leduc.py": 8,
    "plus.py": 10,
}


def describe_not_implemented(exc: NotImplementedError) -> str:
    """A friendly message naming the function that raised NotImplementedError, and its step."""
    tb = exc.__traceback__
    if tb is None:
        return "Not implemented yet. Finish that step first (see LEARNING.md)."
    while tb.tb_next is not None:
        tb = tb.tb_next
    code = tb.tb_frame.f_code
    filename = Path(code.co_filename).name
    step = STEPS.get((filename, code.co_name), STEPS.get(filename))
    which = f"step {step}" if step is not None else "that step"
    return (
        f"Not implemented yet: {code.co_name} in {filename} ({which}). "
        f"Finish {which} first, working through the steps in order (see LEARNING.md)."
    )
