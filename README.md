# Pokerbot

A from-scratch Counterfactual Regret Minimization (CFR) solver, built to
learn how it works. CFR finds strong poker strategies by playing against
itself and tracking what it wishes it had done differently.

**What works now:** it trains on two games.

- **Kuhn poker** has three cards and one bet. Its exact solution is known, and
  the solver checks its answer against that solution.
- **Leduc poker** has six cards, two betting rounds and a public card. There's
  no strategy table to compare with here, so the solver shows that its strategy
  gets harder to beat, and works out a range that must contain the true game
  value.

For both games it measures exploitability: how much a perfect opponent could
win against the strategy. The CFR code only talks to a general game interface,
so it needed no changes for Leduc.

There are two solvers: plain CFR, and **CFR+**, which makes three small changes
to learn faster. One command trains both on Leduc with the same amount of work
and compares them. In its default run, CFR+ ends with an exploitability about 76
times lower.

**What could come next:** Monte Carlo CFR (which samples hands instead of
walking the whole game), playing against the trained bot, or a bigger game.

**To understand the code,** read these files in order. Each one starts by
explaining its idea: [kuhn.py](src/pokerbot/games/kuhn.py) (the rules),
[infoset.py](src/pokerbot/cfr/infoset.py) (regret matching),
[trainer.py](src/pokerbot/cfr/trainer.py) (CFR),
[exploitability.py](src/pokerbot/eval/exploitability.py) (how good a strategy
is), and [plus.py](src/pokerbot/cfr/plus.py) (CFR+).

## Set up

Needs Python 3.11 or newer. From this folder:

```bash
python3.11 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

## Train

```bash
.venv/bin/python -m pokerbot.train_kuhn     # a few seconds
.venv/bin/python -m pokerbot.train_leduc    # about 20 seconds to over a minute
.venv/bin/python -m pokerbot.train_compare  # CFR against CFR+, about 30 seconds or more
```

The first two use plain CFR. Each prints a progress table and the strategy it
learned (for Leduc, only the first betting round), and saves a chart to
`output/kuhn_training.png` or `output/leduc_training.png`. The third prints the
exploitability of both solvers side by side, and saves a chart to
`output/leduc_comparison.png`.

Options: `--iterations`, `--every` (how often to print a row) and `--out` (the
chart's folder). In `train_compare`, `--iterations` and `--every` count CFR+
iterations, and CFR gets twice as many.

## Test

```bash
.venv/bin/pytest
```
