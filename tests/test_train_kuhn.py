"""Tests for the training script's command line: bad arguments and bad output paths."""

import os

import pytest

from pokerbot.report import HEADER
from pokerbot.train_kuhn import main

SHORT_RUN = ["--iterations", "20", "--every", "10"]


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
    assert "game value" not in captured.out  # the table header was never printed


def test_a_normal_run_prints_the_table(tmp_path, capsys):
    """Shows that capsys sees the table, so the "never printed" check above can fail.

    It looks for the whole header, because the summary after training also
    contains the words "game value".
    """
    assert main([*SHORT_RUN, "--out", str(tmp_path)]) == 0
    assert HEADER in capsys.readouterr().out  # HEADER includes "game value"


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
    chart = tmp_path / "kuhn_training.png"
    chart.mkdir()  # a folder where the chart should go, so only the final save fails
    code = main([*SHORT_RUN, "--out", str(tmp_path)])
    captured = capsys.readouterr()
    assert code != 0
    assert "Final average strategy" in captured.out
    assert "Charts saved" not in captured.out
    assert str(chart) in captured.err
