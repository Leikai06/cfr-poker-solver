"""The progress table printed during training, and the charts saved after it.

Also turns a NotImplementedError into a message naming the unfinished function,
for when a later exercise leaves one open.

Tests: .venv/bin/pytest tests/test_report.py -v
"""

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from pokerbot.eval.kuhn_equilibrium import KUHN_GAME_VALUE

HEADER = f"{'iter':>8}  {'game value':>10}  {'J bluff':>7}  {'K bet':>7}  {'K/J':>5}  {'exploit':>9}"


@dataclass
class ProgressRow:
    iteration: int
    game_value: float
    jack_bluff: float
    king_bet: float
    exploitability: float | None


class ProgressReport:
    """Prints one table row per update and keeps the rows for the charts."""

    def __init__(self, out: TextIO = sys.stdout) -> None:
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
        import matplotlib

        matplotlib.use("Agg")  # draw to a file, no window needed
        import matplotlib.pyplot as plt

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        iters = [r.iteration for r in self.rows]
        # A line needs two points to show up. The dots keep a one-row run visible.
        # (`**dots` below passes each entry as a named argument: marker="o", ...)
        dots = {"marker": "o", "markersize": 3}

        fig, (ax_value, ax_rates, ax_exploit) = plt.subplots(3, 1, figsize=(8, 10), sharex=True)

        ax_value.plot(iters, [r.game_value for r in self.rows], label="game value (player 0)", **dots)
        ax_value.axhline(KUHN_GAME_VALUE, linestyle="--", color="gray", label="-1/18 (exact)")
        ax_value.set_ylabel("chips per hand")
        ax_value.set_title("Game value")
        ax_value.legend()

        jack = [r.jack_bluff for r in self.rows]
        ax_rates.plot(iters, jack, label="J bluff (alpha)", **dots)
        ax_rates.plot(iters, [r.king_bet for r in self.rows], label="K bet", **dots)
        ax_rates.plot(iters, [3 * j for j in jack], linestyle="--", label="3 x J bluff", **dots)
        ax_rates.set_ylabel("probability")
        ax_rates.set_title("Player 0 betting: at equilibrium, K bet = 3 x J bluff")
        ax_rates.legend()

        points = [(r.iteration, r.exploitability) for r in self.rows if r.exploitability is not None]
        if points:
            ax_exploit.plot([p[0] for p in points], [max(p[1], 1e-12) for p in points], **dots)
            ax_exploit.set_yscale("log")
        else:
            ax_exploit.text(
                0.5, 0.5, "exploitability: not implemented yet (step 6)",
                ha="center", va="center", transform=ax_exploit.transAxes,
            )
        ax_exploit.set_ylabel("chips per hand")
        ax_exploit.set_title("Exploitability (lower is better, 0 = equilibrium)")
        ax_exploit.set_xlabel("iteration")

        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
        return path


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
