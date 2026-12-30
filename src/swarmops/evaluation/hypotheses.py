"""Which hypotheses were already written when somebody opened a test suite."""

import shutil
import subprocess  # nosec B404
from pathlib import Path
from typing import Final

_FILE: Final = "experiments/hipotesis.md"


def commit() -> str:
    """The one that wrote them last, in the clone that this very file belongs to.

    It is an error if they are not in a commit just as they are now, or if nobody can tell.
    """
    try:
        tracked = _git("ls-files", "--", f":/{_FILE}")
        changed = _git("status", "--porcelain", "--", f":/{_FILE}")
        shallow = _git("rev-parse", "--is-shallow-repository") == "true"
        written = _git("log", "-1", "--format=%H", "--", f":/{_FILE}")
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError(f"only a clone of the repository says which commit wrote {_FILE}") from error
    if shallow:
        raise ValueError(f"this clone does not say which commit wrote {_FILE}: run `git fetch --unshallow` first")
    if changed or not tracked:
        raise ValueError(f"{_FILE} is not in a commit as it is now, and a test suite is opened to answer it")
    return written


def _git(*arguments: str) -> str:
    """Ask git, without a shell and with nothing that comes from outside."""
    git = shutil.which("git")
    if git is None:
        raise FileNotFoundError("git")
    order = [git, "-C", str(Path(__file__).parent), *arguments]
    run = subprocess.run(order, check=True, capture_output=True, text=True, timeout=30)  # noqa: S603  # nosec B603
    return run.stdout.strip()
