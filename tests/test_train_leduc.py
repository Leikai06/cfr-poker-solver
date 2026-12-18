"""Tests for the Leduc training command: what it prints, its chart, and bad arguments."""

import io
import os
import re

import matplotlib.pyplot as plt
import pytest

from pokerbot import train_leduc
from pokerbot.cfr.trainer import CFRTrainer
from pokerbot.eval.expected_value import expected_value
from pokerbot.games.leduc import LeducPoker
from pokerbot.leduc_report import (
    LeducProgressReport,
    LeducProgressRow,
    print_round_one_strategy,
)
from pokerbot.train_leduc import main

SHORT_RUN = ["--iterations", "4", "--every", "2"]


# --- A normal run ----------------------------------------------------------


@pytest.fixture(scope="module")
def short_run(tmp_path_factory):
    """(exit code, printed text, output folder) of one very short run."""
    out = tmp_path_factory.mktemp("leduc") / "new folder"
    printed = io.StringIO()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("sys.stdout", printed)
        code = main([*SHORT_RUN, "--out", str(out)])
    return code, printed.getvalue(), out


def test_progress_table(short_run):
    code, printed, _ = short_run
    lines = printed.splitlines()
    assert code == 0
    assert lines[0].split() == ["iter", "game", "value", "exploit"]
    assert [line.split()[0] for line in lines[2:4]] == ["2", "4"]
    assert all(len(line.split()) == 3 for line in lines[2:4])


def test_rows_appear_while_training_runs(tmp_path, capsys, monkeypatch):
    real_iteration = CFRTrainer.train_iteration
    iterations_run = []

    def stop_at_the_fourth(trainer):
        iterations_run.append(1)
        if len(iterations_run) == 4:
            raise KeyboardInterrupt
        return real_iteration(trainer)

    monkeypatch.setattr(CFRTrainer, "train_iteration", stop_at_the_fourth)
    with pytest.raises(KeyboardInterrupt):
        main([*SHORT_RUN, "--out", str(tmp_path)])
    assert capsys.readouterr().out.splitlines()[-1].split()[0] == "2"


def test_results_after_training(short_run):
    _, printed, out = short_run
    assert re.search(r"Known value for player 0: +-0\.0856\b", printed)

    solver_value = float(re.search(r"Solver's value: +(-?\d+\.\d{4})\b", printed)[1])
    last_row = printed.splitlines()[3].split()
    assert solver_value == pytest.approx(float(last_row[1]), abs=1e-4)

    found = re.search(r"Guaranteed range: +(-?\d+\.\d{4}) to (-?\d+\.\d{4})\b.*\n +Why: .+", printed)
    low, high = float(found[1]), float(found[2])
    assert low < -0.0856 < high
    assert high - low == pytest.approx(2 * float(last_row[2]), abs=2e-4)
    assert f"saved to {out / 'leduc_training.png'}" in printed


def test_printed_values_are_for_player_0(short_run):
    """Player 1's value is the same number with the sign flipped."""
    _, printed, _ = short_run
    trainer = CFRTrainer(LeducPoker())
    trainer.train(4)  # as many iterations as SHORT_RUN
    expected = expected_value(trainer.game, trainer.average_strategy(), player=0)
    assert abs(expected) > 0.01  # far enough from 0 for a wrong sign to show

    last_row = printed.splitlines()[3].split()
    assert float(last_row[1]) == pytest.approx(expected, abs=1e-5)
    solver_value = float(re.search(r"Solver's value: +(-?\d+\.\d{4})\b", printed)[1])
    assert solver_value == pytest.approx(expected, abs=1e-4)


def test_chart_is_saved(short_run):
    _, _, out = short_run
    assert (out / "leduc_training.png").stat().st_size > 0


def test_default_run_length(tmp_path, monkeypatch):
    runs = []

    def record_run(iterations, every, out):
        runs.append((iterations, every))
        return 0

    monkeypatch.chdir(tmp_path)  # the default chart folder is created here
    monkeypatch.setattr(train_leduc, "run", record_run)
    assert main([]) == 0
    assert runs == [(2_000, 200)]


# --- The round 1 strategy table --------------------------------------------


def test_round_one_strategy_table():
    # Every information set gets its own numbers, so a swapped row would show.
    strategy = {}
    for i, card in enumerate("JQK"):
        for j, betting in enumerate(["", "c", "r", "cr", "rr", "crr"]):
            p = (10 * i + j) / 100
            if betting in ("", "c"):
                strategy[f"{card}:{betting}"] = {"c": p, "r": 1 - p}
            elif betting in ("r", "cr"):
                strategy[f"{card}:{betting}"] = {"f": p, "c": 0.25, "r": 0.75 - p}
            else:
                strategy[f"{card}:{betting}"] = {"f": p, "c": 1 - p}
    strategy["KQ:cc/"] = {"c": 0.5, "r": 0.5}  # round 2: not shown

    out = io.StringIO()
    print_round_one_strategy(strategy, out)
    lines = [line.split() for line in out.getvalue().splitlines()]

    assert ["infoset", "fold", "call", "raise"] in lines
    rows = [line for line in lines if line and ":" in line[0]]  # keys look like "K:r"
    assert len(rows) == 18
    assert {row[0] for row in rows} == set(strategy) - {"KQ:cc/"}
    for key, *shown in rows:
        expected = [strategy[key].get(action) for action in "fcr"]
        assert shown == ["-" if p is None else f"{p:.3f}" for p in expected]

    heading = None
    shown_under = {}
    for line in lines:
        if line[2:] == ["to", "act"]:
            heading = " ".join(line)
        elif line and ":" in line[0]:
            shown_under[line[0]] = heading
    assert shown_under["J:"] == "Player 0 to act"
    assert shown_under["J:c"] == "Player 1 to act"


# --- The chart -------------------------------------------------------------


def finished_chart(rows, path, monkeypatch):
    """Save a chart of `rows`, and return the figure to look inside it."""
    report = LeducProgressReport(io.StringIO())
    for row in rows:
        report.add(row)
    closed = []
    with monkeypatch.context() as patch:
        patch.setattr(plt, "close", closed.append)  # keep the finished figure to inspect
        report.save_charts(path, known_value=-0.0856)
    [figure] = closed
    plt.close(figure)
    return figure


def test_chart_contents(tmp_path, monkeypatch):
    rows = [LeducProgressRow(100, -0.09, 0.2), LeducProgressRow(200, -0.08, 0.1)]
    figure = finished_chart(rows, tmp_path / "c.png", monkeypatch)
    value_panel, exploit_panel = figure.axes

    value_line, known_line = value_panel.lines
    assert list(value_line.get_xdata()) == [100, 200]
    assert list(value_line.get_ydata()) == [-0.09, -0.08]
    assert set(known_line.get_ydata()) == {-0.0856}
    assert known_line.get_linestyle() == "--"
    assert known_line.get_label() == "known value (-0.0856)"
    assert value_panel.get_legend() is not None

    [exploit_line] = exploit_panel.lines
    assert list(exploit_line.get_ydata()) == [0.2, 0.1]
    assert exploit_panel.get_yscale() == "log"


def test_single_row_chart_shows_every_series(tmp_path, monkeypatch):
    """A line needs two points to be drawn, so one row is only visible as a marker."""
    figure = finished_chart([LeducProgressRow(100, -0.09, 0.2)], tmp_path / "c.png", monkeypatch)
    data_lines = [ax.lines[0] for ax in figure.axes]
    assert len(data_lines) == 2
    for line in data_lines:
        assert line.get_marker() != "None"
        assert line.get_markersize() > 0


# --- Bad arguments: the same behavior as train_kuhn ------------------------


@pytest.mark.parametrize("flag", ["--iterations", "--every"])
@pytest.mark.parametrize("text", ["1e4", "abc", "1.5", "0"])
def test_bad_number_gets_a_readable_message(flag, text, capsys):
    with pytest.raises(SystemExit) as stopped:
        main([flag, text])
    assert stopped.value.code != 0
    err = capsys.readouterr().err
    assert f"argument {flag}: must be a whole number of at least 1, like 10000" in err


def assert_stopped_before_training(code, captured, path):
    assert code != 0
    assert len(captured.err.splitlines()) == 1
    assert str(path) in captured.err
    assert captured.out == ""


def test_out_is_an_existing_file(tmp_path, capsys):
    out = tmp_path / "notes.txt"
    out.write_text("keep me")
    code = main([*SHORT_RUN, "--out", str(out)])
    captured = capsys.readouterr()
    assert_stopped_before_training(code, captured, out)
    assert "it's a file, not a folder" in captured.err
    assert out.read_text() == "keep me"


@pytest.mark.skipif(os.name == "nt", reason="uses Unix folder permissions")
def test_out_is_an_unwritable_folder(tmp_path, capsys):
    out = tmp_path / "locked"
    out.mkdir()
    out.chmod(0o555)  # read and enter, but not write
    if os.access(out, os.W_OK):
        pytest.skip("this user (root?) can write to read-only folders")
    code = main([*SHORT_RUN, "--out", str(out)])
    assert_stopped_before_training(code, capsys.readouterr(), out)


def test_failed_save_keeps_the_printed_results(tmp_path, capsys):
    chart = tmp_path / "leduc_training.png"
    chart.mkdir()  # a folder where the chart should go, so only the final save fails
    code = main([*SHORT_RUN, "--out", str(tmp_path)])
    captured = capsys.readouterr()
    assert code != 0
    assert "Guaranteed range" in captured.out
    assert "saved to" not in captured.out
    assert str(chart) in captured.err
