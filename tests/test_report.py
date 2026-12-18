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


def test_single_row_chart_shows_every_series(tmp_path, monkeypatch):
    """A line needs two points to be drawn, so one row is only visible as a marker."""
    report = ProgressReport(io.StringIO())
    report.add(ProgressRow(500, -0.05, 0.2, 0.6, 0.01))
    closed = []
    monkeypatch.setattr(plt, "close", closed.append)  # keep the finished figure to inspect
    report.save_charts(tmp_path / "c.png")
    monkeypatch.undo()
    [figure] = closed
    # The gray -1/18 line isn't data: axhline gives it x values of 0 and 1.
    data_lines = [
        line for ax in figure.axes for line in ax.lines if list(line.get_xdata()) == [500]
    ]
    plt.close(figure)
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
