"""Step 7: the full run. Does the solver find the known solution?

Run just these tests with:
    .venv/bin/pytest tests/test_step7_equilibrium.py -v

These use the code from all of steps 1-6. They train for 10,000 iterations
once and check the result three ways: game value, equilibrium shape,
exploitability.
"""

import pytest

from pokerbot.cfr.trainer import CFRTrainer
from pokerbot.eval.expected_value import expected_value
from pokerbot.eval.exploitability import exploitability
from pokerbot.eval.kuhn_equilibrium import KUHN_GAME_VALUE, check_kuhn_equilibrium
from pokerbot.games.kuhn import KuhnPoker
from pokerbot.train_kuhn import main

game = KuhnPoker()


def trained_strategy(iterations):
    trainer = CFRTrainer(game)
    trainer.train(iterations)
    return trainer.average_strategy()


@pytest.fixture(scope="module")
def trained():
    return trained_strategy(10_000)


def test_game_value_is_minus_one_eighteenth(trained):
    assert expected_value(game, trained) == pytest.approx(KUHN_GAME_VALUE, abs=0.001)


def test_matches_equilibrium_family(trained):
    assert check_kuhn_equilibrium(trained, tol=0.03) == []


def test_exploitability_small(trained):
    assert exploitability(game, trained) < 0.006


def test_exploitability_shrinks():
    assert exploitability(game, trained_strategy(100)) > exploitability(game, trained_strategy(2000))


def test_main_runs_end_to_end(tmp_path, capsys):
    code = main(["--iterations", "200", "--every", "100", "--out", str(tmp_path)])
    out = capsys.readouterr().out
    assert code == 0, out
    assert (tmp_path / "kuhn_training.png").exists()
    assert "-0.0556" in out


@pytest.mark.parametrize("flag", ["--iterations", "--every"])
def test_main_rejects_non_positive(flag):
    with pytest.raises(SystemExit):
        main([flag, "0"])
