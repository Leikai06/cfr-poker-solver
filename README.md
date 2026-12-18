# Pokerbot

A from-scratch Counterfactual Regret Minimization (CFR) solver, built to
learn how it works. CFR finds strong poker strategies by playing against
itself and tracking what it wishes it had done differently.

**What works now:** it solves Kuhn poker, a three-card game with a known
exact solution, and checks its answer against that solution. It also measures
exploitability: how much a perfect opponent could win against the strategy.
The CFR code only talks to a general game interface, so bigger games (Leduc
next) can be added later.

**To understand the code, start with [LEARNING.md](LEARNING.md).**

## Set up

Needs Python 3.11 or newer. From this folder:

```bash
python3.11 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

## Train

```bash
.venv/bin/python -m pokerbot.train_kuhn
```

This prints a progress table and the final strategy, and saves a chart to
`output/kuhn_training.png`. Options: `--iterations`, `--every` (how often to
print a row) and `--out` (the chart's folder).

## Test

```bash
.venv/bin/pytest
```
