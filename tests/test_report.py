"""Tests for the progress table, the charts and the not-implemented message."""

import io

import matplotlib.pyplot as plt
import pytest

from pokerbot.report import ProgressReport, ProgressRow, describe_not_implemented


def rows():
    return [
        ProgressRow(1000, -0.05, 0.20, 0.61, 0.004),
        ProgressRow(2000, -0.055, 0.21, 0.63, None),
    ]


def test_header_printed_once():
    out = io.StringIO()
    report = ProgressReport(out)
    for row in rows():
        report.add(row)
    lines = out.getvalue().strip().splitlines()
    assert sum("game value" in line for line in lines) == 1
    assert len(lines) == 4  # header, separator, 2 rows
    assert report.rows == rows()


def test_missing_exploitability_shows_dash():
    out = io.StringIO()
    report = ProgressReport(out)
    report.add(rows()[1])
    assert out.getvalue().strip().splitlines()[-1].endswith("-")


def test_ratio_dash_when_no_bluffing():
    out = io.StringIO()
    ProgressReport(out).add(ProgressRow(10, -0.05, 0.0, 0.0, None))
    row_line = out.getvalue().strip().splitlines()[-1]
    assert row_line.split()[4] == "-"


def test_save_charts_creates_dir(tmp_path):
    report = ProgressReport(io.StringIO())
    for row in rows():
        report.add(row)
    path = report.save_charts(tmp_path / "a" / "b" / "c.png")
    assert path.exists()
    assert path.stat().st_size > 0


def test_save_charts_without_exploitability(tmp_path):
    report = ProgressReport(io.StringIO())
    report.add(ProgressRow(10, -0.05, 0.2, 0.6, None))
    assert report.save_charts(tmp_path / "c.png").exists()


def finished_chart(report, path, monkeypatch):
    """Save the report's chart, and return the figure to look inside it."""
    closed = []
    with monkeypatch.context() as patch:
        patch.setattr(plt, "close", closed.append)  # keep the finished figure to inspect
        report.save_charts(path)
    [figure] = closed
    plt.close(figure)
    return figure


def test_chart_contents(tmp_path, monkeypatch):
    report = ProgressReport(io.StringIO())
    report.add(ProgressRow(100, -0.07, 0.10, 0.50, 0.2))
    report.add(ProgressRow(200, -0.06, 0.15, 0.55, None))  # no exploitability: left out
    report.add(ProgressRow(300, -0.05, 0.20, 0.65, 0.1))
    figure = finished_chart(report, tmp_path / "c.png", monkeypatch)
    value_panel, rates_panel, exploit_panel = figure.axes

    value_line, known_line = value_panel.lines
    assert list(value_line.get_xdata()) == [100, 200, 300]
    assert list(value_line.get_ydata()) == [-0.07, -0.06, -0.05]
    assert set(known_line.get_ydata()) == {-1 / 18}

    rates = {line.get_label(): line for line in rates_panel.lines}
    assert set(rates) == {"J bluff (alpha)", "K bet", "3 x J bluff"}
    assert all(list(line.get_xdata()) == [100, 200, 300] for line in rates.values())
    assert list(rates["J bluff (alpha)"].get_ydata()) == [0.10, 0.15, 0.20]
    assert list(rates["K bet"].get_ydata()) == [0.50, 0.55, 0.65]
    assert list(rates["3 x J bluff"].get_ydata()) == pytest.approx([0.30, 0.45, 0.60])

    [exploit_line] = exploit_panel.lines
    assert list(exploit_line.get_xdata()) == [100, 300]
    assert list(exploit_line.get_ydata()) == [0.2, 0.1]

    assert exploit_panel.get_xlabel() == "iteration"  # the bottom panel's label is for all three


def test_single_row_chart_shows_every_series(tmp_path, monkeypatch):
    """A line needs two points to be drawn, so one row is only visible as a marker."""
    report = ProgressReport(io.StringIO())
    report.add(ProgressRow(500, -0.05, 0.2, 0.6, 0.01))
    figure = finished_chart(report, tmp_path / "c.png", monkeypatch)
    # The gray -1/18 line isn't data: axhline gives it x values of 0 and 1.
    data_lines = [
        line for ax in figure.axes for line in ax.lines if list(line.get_xdata()) == [500]
    ]
    assert len(data_lines) == 5  # value, J bluff, K bet, 3 x J bluff, exploitability
    for line in data_lines:
        assert line.get_marker() != "None", f"no marker on {line.get_label()!r}"
        assert line.get_markersize() > 0


@pytest.mark.parametrize(
    "filename, function, step",
    [
        ("kuhn.py", "utility", "step 1"),
        ("infoset.py", "current_strategy", "step 2"),
        ("trainer.py", "cfr", "step 3"),
        ("trainer.py", "train", "step 4"),
        ("expected_value.py", "expected_value", "step 5"),
        ("exploitability.py", "exploitability", "step 6"),
        ("leduc.py", "utility", "step 8"),
        ("plus.py", "train_iteration", "step 10"),
    ],
)
def test_describe_not_implemented_names_step(filename, function, step):
    namespace = {}
    exec(compile(f"def {function}():\n    raise NotImplementedError\n", filename, "exec"), namespace)
    try:
        namespace[function]()
    except NotImplementedError as exc:
        message = describe_not_implemented(exc)
    assert step in message
    assert function in message


def test_describe_not_implemented():
    def foo():
        raise NotImplementedError

    try:
        foo()
    except NotImplementedError as exc:
        message = describe_not_implemented(exc)
    assert "foo" in message
    assert "test_report.py" in message
    assert "LEARNING.md" in message
