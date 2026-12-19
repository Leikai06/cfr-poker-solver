"""Tests for the Kuhn training command: the numbers it prints, and bad arguments."""

import io
import os

import pytest

from pokerbot.cfr.trainer import CFRTrainer
from pokerbot.eval.expected_value import expected_value
from pokerbot.eval.exploitability import exploitability
from pokerbot.eval.kuhn_equilibrium import check_kuhn_equilibrium, kuhn_equilibrium_strategy
from pokerbot.games.kuhn import KuhnPoker
from pokerbot.report import HEADER
from pokerbot.train_kuhn import main

SHORT_RUN = ["--iterations", "20", "--every", "10"]


# --- The numbers a normal run prints ---------------------------------------


@pytest.fixture(scope="module")
def short_run_lines(tmp_path_factory):
    """The lines printed by one very short run."""
    printed = io.StringIO()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("sys.stdout", printed)
        code = main([*SHORT_RUN, "--out", str(tmp_path_factory.mktemp("kuhn"))])
    assert code == 0
    return printed.getvalue().splitlines()


@pytest.fixture(scope="module")
def expected_strategies():
    """{iteration: average strategy} at each row of SHORT_RUN, straight from a trainer."""
    trainer = CFRTrainer(KuhnPoker())
    strategies = {}

    def keep_strategy(iteration, running_value):
        strategies[iteration] = trainer.average_strategy()

    trainer.train(20, keep_strategy, every=10)
    return strategies


def test_progress_table_numbers(short_run_lines, expected_strategies):
    """Every column of every row, so a swapped, doubled or negated number shows."""
    game = KuhnPoker()
    assert short_run_lines[0] == HEADER
    rows = [line.split() for line in short_run_lines[2 : short_run_lines.index("")]]
    assert [row[0] for row in rows] == ["10", "20"]
    for row, strategy in zip(rows, expected_strategies.values()):
        value, jack_bluff, king_bet, ratio, exploit = [float(text) for text in row[1:]]
        assert value == pytest.approx(expected_value(game, strategy, player=0), abs=1e-5)
        assert jack_bluff == pytest.approx(strategy["J"]["b"], abs=1e-3)
        assert king_bet == pytest.approx(strategy["K"]["b"], abs=1e-3)
        assert ratio == pytest.approx(strategy["K"]["b"] / strategy["J"]["b"], abs=1e-2)
        assert exploit == pytest.approx(exploitability(game, strategy), abs=1e-5)


def test_final_strategy_table(short_run_lines, expected_strategies):
    strategy = expected_strategies[20]
    lines = [line.split() for line in short_run_lines]
    header = lines.index(["infoset", "pass", "bet"])
    rows = lines[header + 1 : header + 13]  # one row for each of the 12 information sets
    assert {row[0] for row in rows} == set(strategy)
    for key, shown_pass, shown_bet in rows:
        assert shown_pass == f"{strategy[key]['p']:.3f}"
        assert shown_bet == f"{strategy[key]['b']:.3f}"


def test_short_run_does_not_claim_the_equilibrium(short_run_lines, expected_strategies):
    """20 iterations are too few, so the command must list what is still off."""
    problems = check_kuhn_equilibrium(expected_strategies[20])
    assert problems
    start = short_run_lines.index("Not (yet) matching the known equilibrium:") + 1
    assert short_run_lines[start : start + len(problems)] == [f"  - {p}" for p in problems]
    assert not any("Matches the known equilibrium" in line for line in short_run_lines)


def test_claims_the_equilibrium_when_the_strategy_matches(tmp_path, capsys, monkeypatch):
    """The trainer is made to return an exact equilibrium, so no long run is needed."""
    monkeypatch.setattr(CFRTrainer, "average_strategy", lambda self: kuhn_equilibrium_strategy(0.2))
    assert main([*SHORT_RUN, "--out", str(tmp_path)]) == 0
    printed = capsys.readouterr().out
    assert "Matches the known equilibrium (alpha = 0.200)." in printed
    assert "Not (yet) matching" not in printed


# --- Bad arguments and bad output paths ------------------------------------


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
