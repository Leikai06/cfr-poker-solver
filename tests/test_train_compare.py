"""Tests for the command that compares CFR and CFR+ on Leduc."""

import io
import os
import re
from types import SimpleNamespace

import matplotlib.pyplot as plt
import pytest

from pokerbot import train_compare
from pokerbot.cfr import plus as plus_module
from pokerbot.cfr.plus import CFRPlusTrainer
from pokerbot.cfr.trainer import CFRTrainer
from pokerbot.eval.expected_value import expected_value
from pokerbot.eval.exploitability import exploitability
from pokerbot.games.leduc import LeducPoker
from pokerbot.train_compare import ComparisonRow, main, save_comparison_chart, times_lower
from pokerbot.train_leduc import LEDUC_GAME_VALUE, guaranteed_range

# 3 isn't a multiple of 2, so the last row comes after a shorter step.
SHORT_RUN = ["--iterations", "3", "--every", "2"]


# --- A normal run ----------------------------------------------------------


@pytest.fixture(scope="module")
def short_run(tmp_path_factory):
    """One very short run: exit code, printed text, output folder, finished chart."""
    out = tmp_path_factory.mktemp("compare") / "new folder"
    printed = io.StringIO()
    closed = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("sys.stdout", printed)
        patch.setattr(plt, "close", closed.append)  # keep the finished figure to inspect
        code = main([*SHORT_RUN, "--out", str(out)])
    [figure] = closed
    plt.close(figure)
    return SimpleNamespace(code=code, printed=printed.getvalue(), out=out, figure=figure)


@pytest.fixture(scope="module")
def expected():
    """What each row should show, from trainers that know nothing of the command.

    {passes: {solver: its average strategy}}. An iteration is one pass for CFR
    and two for CFR+, so CFR trains for `passes` iterations and CFR+ for half.
    """
    strategies = {}
    for passes in (4, 6):
        cfr, plus = CFRTrainer(LeducPoker()), CFRPlusTrainer(LeducPoker())
        cfr.train(passes)
        plus.train(passes // 2)
        strategies[passes] = {"CFR": cfr.average_strategy(), "CFR+": plus.average_strategy()}
    return strategies


def table_rows(printed):
    """The cells of each table row: the lines between the dashes and the next empty line."""
    lines = printed.splitlines()
    [dashes] = [i for i, line in enumerate(lines) if line and set(line) == {"-"}]
    return [line.split() for line in lines[dashes + 1 : lines.index("", dashes)]]


def test_table_matches_separately_trained_solvers(short_run, expected):
    assert short_run.code == 0
    rows = table_rows(short_run.printed)
    assert [row[0] for row in rows] == ["4", "6"]
    for row, strategies in zip(rows, expected.values()):
        cfr = exploitability(LeducPoker(), strategies["CFR"])
        plus = exploitability(LeducPoker(), strategies["CFR+"])
        assert float(row[1]) == pytest.approx(cfr, abs=1e-5)
        assert float(row[2]) == pytest.approx(plus, abs=1e-5)
        assert row[3] == times_lower(cfr, plus)  # its format is tested below


def test_output_says_both_do_the_same_number_of_passes(short_run):
    start = short_run.printed.split("---")[0]
    assert "same number of passes" in start
    assert "3 iterations of CFR+" in start
    assert "6 iterations of CFR" in start


def test_output_explains_its_numbers(short_run):
    start, _, end = short_run.printed.partition("---")
    assert "below 1x means CFR+ is still behind" in start
    assert "value = what player 0 wins per hand" in end
    assert "player 0's strategy averages at least the low end" in end
    assert "player 1's strategy gives up at most the high end" in end


def test_one_iteration_is_singular(tmp_path, capsys):
    assert main(["--iterations", "1", "--out", str(tmp_path)]) == 0
    printed = capsys.readouterr().out
    assert "1 iteration of CFR+" in printed
    assert "2 iterations of CFR," in printed


def test_rows_appear_while_training_runs(tmp_path, capsys, monkeypatch):
    real_iteration = CFRPlusTrainer.train_iteration

    def stop_at_the_third(trainer):
        if trainer.iterations_done == 2:
            raise KeyboardInterrupt
        return real_iteration(trainer)

    monkeypatch.setattr(CFRPlusTrainer, "train_iteration", stop_at_the_third)
    with pytest.raises(KeyboardInterrupt):
        main([*SHORT_RUN, "--out", str(tmp_path)])
    last_row = capsys.readouterr().out.splitlines()[-1].split()
    assert last_row[0] == "4"
    assert len(last_row) == 4  # both solvers' numbers are already there


@pytest.mark.parametrize("solver", ["CFR", "CFR+"])
def test_results_after_training(short_run, expected, solver):
    """The value must come from the average strategy, not from train's running average."""
    number = r"(-?\d+\.\d{5})"
    assert f"Known value for player 0: {LEDUC_GAME_VALUE:.5f}" in short_run.printed
    found = re.search(
        rf"^{re.escape(solver)}: +value {number}, guaranteed range {number} to {number}$",
        short_run.printed,
        re.MULTILINE,
    )
    value, low, high = [float(text) for text in found.groups()]
    strategy = expected[6][solver]
    assert value == pytest.approx(expected_value(LeducPoker(), strategy), abs=1e-5)
    assert (low, high) == pytest.approx(guaranteed_range(LeducPoker(), strategy), abs=1e-5)


def test_default_run_length(tmp_path, monkeypatch):
    runs = []

    def record_run(iterations, every, out):
        runs.append((iterations, every))
        return 0

    monkeypatch.chdir(tmp_path)  # the default chart folder is created here
    monkeypatch.setattr(train_compare, "run", record_run)
    assert main([]) == 0
    assert runs == [(800, 80)]


def test_help_explains_what_iterations_counts(capsys):
    with pytest.raises(SystemExit) as stopped:
        main(["--help"])
    assert stopped.value.code == 0
    text = " ".join(capsys.readouterr().out.split())  # undo the line wrapping
    assert "--iterations and --every count CFR+ iterations" in text
    assert "CFR gets twice as many" in text
    assert "same number of passes" in text


def test_unfinished_exercise_gets_a_readable_message(tmp_path, capsys, monkeypatch):
    """The message names the step by file name, so the stand-in is compiled as "plus.py"."""
    code = "def reset_negative_regrets(node):\n    raise NotImplementedError\n"
    stand_in = {}
    exec(compile(code, "plus.py", "exec"), stand_in)
    monkeypatch.setattr(plus_module, "reset_negative_regrets", stand_in["reset_negative_regrets"])
    assert main([*SHORT_RUN, "--out", str(tmp_path)]) == 1
    last_line = capsys.readouterr().out.splitlines()[-1]
    assert "reset_negative_regrets in plus.py (step 10)" in last_line


# --- How many times lower --------------------------------------------------


@pytest.mark.parametrize(
    "cfr, plus, shown",
    [
        (0.03, 0.01, "3.0x"),
        (0.01, 0.01, "1.0x"),
        (0.01, 0.02, "0.50x"),  # CFR+ is worse here
        (0.59116, 0.61044, "0.97x"),  # and here, but only a little
        (0.9999, 1.0, "0.99x"),  # still worse, so it must not look like a tie
        (0.01, 0.0, "-"),
        (0.01, -1e-17, "-"),  # a rounding error away from 0
        (0.01, 0.000004, "-"),  # the table shows this as 0.00000
        (0.0, 0.0, "-"),
    ],
)
def test_times_lower(cfr, plus, shown):
    assert times_lower(cfr, plus) == shown


# --- The chart -------------------------------------------------------------


def test_chart_is_saved(short_run):
    chart = short_run.out / "leduc_comparison.png"
    assert chart.stat().st_size > 0
    assert f"Chart saved to {chart}" in short_run.printed


def test_chart_contents(short_run, expected):
    [panel] = short_run.figure.axes
    lines = {line.get_label(): line for line in panel.lines}
    assert set(lines) == {"CFR", "CFR+"}
    for solver, line in lines.items():
        exact = [exploitability(LeducPoker(), by_solver[solver]) for by_solver in expected.values()]
        assert list(line.get_xdata()) == [4, 6]
        assert list(line.get_ydata()) == pytest.approx(exact)
    assert lines["CFR"].get_color() != lines["CFR+"].get_color()
    assert [text.get_text() for text in panel.get_legend().get_texts()] == ["CFR", "CFR+"]
    assert panel.get_yscale() == "log"
    assert "passes" in panel.get_xlabel()
    assert "exploitability" in panel.get_ylabel()


def test_chart_with_one_row_and_an_exploitability_of_0(tmp_path, monkeypatch):
    """One row is only visible as a marker, and a log scale has no place for 0."""
    closed = []
    with monkeypatch.context() as patch:
        patch.setattr(plt, "close", closed.append)
        save_comparison_chart([ComparisonRow(2, 0.5, 0.0)], tmp_path / "c.png")
    [figure] = closed
    plt.close(figure)
    [panel] = figure.axes
    assert len(panel.lines) == 2
    for line in panel.lines:
        assert line.get_marker() != "None"
        assert min(line.get_ydata()) > 0


# --- Bad arguments: the same behavior as train_leduc -----------------------


@pytest.mark.parametrize("flag", ["--iterations", "--every"])
@pytest.mark.parametrize("text", ["1e4", "0"])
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
    chart = tmp_path / "leduc_comparison.png"
    chart.mkdir()  # a folder where the chart should go, so only the final save fails
    code = main([*SHORT_RUN, "--out", str(tmp_path)])
    captured = capsys.readouterr()
    assert code != 0
    assert "guaranteed range" in captured.out
    assert "saved to" not in captured.out
    assert str(chart) in captured.err
