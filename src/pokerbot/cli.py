"""What the training commands share: their options, and checks on the chart folder.

Used by train_kuhn.py and train_leduc.py, so both treat bad numbers and bad
output folders the same way.

Tests: .venv/bin/pytest tests/test_train_kuhn.py tests/test_train_leduc.py -v
"""

import argparse
import errno
import sys
import tempfile
from pathlib import Path


def positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        value = 0  # not a whole number: rejected below, with the same message
    if value < 1:
        raise argparse.ArgumentTypeError("must be a whole number of at least 1, like 10000")
    return value


def parse_args(
    argv: list[str] | None, description: str, iterations: int, every: int
) -> argparse.Namespace:
    """Read --iterations, --every and --out.

    `iterations` and `every` are the defaults. Each game passes its own,
    because one iteration takes much longer on a bigger game.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--iterations", type=positive_int, default=iterations)
    parser.add_argument("--every", type=positive_int, default=every, help="print a row every N iterations")
    parser.add_argument("--out", default="output", help="folder for the chart")
    return parser.parse_args(argv)


def prepare_chart_folder(folder: Path) -> None:
    """Create `folder` if needed and check that files can be written in it.

    Raises OSError if not. Called before training, so a bad --out stops the
    run at once instead of losing the chart at the end.
    """
    if folder.is_file():
        # mkdir would only say "File exists", which doesn't explain the problem.
        raise NotADirectoryError(errno.ENOTDIR, "it's a file, not a folder", str(folder))
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile(dir=folder):
        pass  # being able to create a file is the check; it deletes itself


def print_save_error(path: Path, exc: OSError) -> None:
    """One line on stderr naming the path that can't be written, and why."""
    print(f"Can't save the chart to {path}: {exc.strerror or exc}", file=sys.stderr)
