"""What Leduc training prints and draws: progress table, round 1 strategy, chart.

The chart panels themselves come from report.py, shared with Kuhn.

Tests: .venv/bin/pytest tests/test_train_leduc.py -v
"""

from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from pokerbot.games.base import Strategy
from pokerbot.games.kuhn import CARD_NAMES
from pokerbot.games.leduc import CALL, FOLD, RAISE
from pokerbot.report import draw_exploitability, draw_game_value, open_chart, save_chart

HEADER = f"{'iter':>8}  {'game value':>10}  {'exploit':>9}"

# The betting so far at each round 1 decision, grouped by who is to act.
ROUND_ONE_BETTING = {
    "Player 0": ["", "cr", "rr"],
    "Player 1": ["c", "r", "crr"],
}


@dataclass
class LeducProgressRow:
    iteration: int
    game_value: float
    exploitability: float


class LeducProgressReport:
    """Prints one table row per update and keeps the rows for the chart.

    `out` is where the rows go. With None, print uses standard output.
    """

    def __init__(self, out: TextIO | None = None) -> None:
        self.out = out
        self.rows: list[LeducProgressRow] = []

    def add(self, row: LeducProgressRow) -> None:
        if not self.rows:
            print(HEADER, file=self.out)
            print("-" * len(HEADER), file=self.out)
        self.rows.append(row)
        print(
            f"{row.iteration:>8}  {row.game_value:>10.5f}  {row.exploitability:>9.5f}",
            file=self.out,
            flush=True,  # show the row now, not when training ends
        )

    def save_charts(self, path: Path, known_value: float) -> Path:
        """Save a PNG with two panels: game value and exploitability."""
        figure, (ax_value, ax_exploit) = open_chart(panels=2, height=7)
        iterations = [r.iteration for r in self.rows]
        draw_game_value(
            ax_value,
            iterations,
            [r.game_value for r in self.rows],
            known_value,
            f"known value ({known_value:.4f})",
        )
        draw_exploitability(ax_exploit, iterations, [r.exploitability for r in self.rows])
        return save_chart(figure, path)


def print_round_one_strategy(strategy: Strategy, out: TextIO | None = None) -> None:
    """Print the strategy at the 18 information sets of round 1.

    The other 270 are in round 2, too many to read in a table. An action that
    isn't legal shows "-", which is different from a legal action that is
    never chosen (0.000).
    """
    print("Round 1 average strategy (probability of each action, - = not legal):", file=out)
    print("  infoset = own card : betting so far (c = check or call, r = bet or raise)", file=out)
    for player, histories in ROUND_ONE_BETTING.items():
        print(file=out)
        print(f"  {player} to act", file=out)
        print(f"  {'infoset':>7}  {'fold':>6}  {'call':>6}  {'raise':>6}", file=out)
        for history in histories:
            for card in CARD_NAMES:
                key = f"{card}:{history}"
                cells = [
                    f"{strategy[key][action]:6.3f}" if action in strategy[key] else f"{'-':>6}"
                    for action in (FOLD, CALL, RAISE)
                ]
                print(f"  {key:>7}  {'  '.join(cells)}", file=out)
