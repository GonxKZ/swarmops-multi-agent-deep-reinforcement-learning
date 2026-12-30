"""Catalogues to write in, so that the tests leave that of the package as it is."""

import shutil
from importlib.resources import files
from pathlib import Path

import pytest

from swarmops.maps import catalogue

PACKAGE = Path(str(files("swarmops.maps")))


@pytest.fixture
def shelf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty catalogue."""
    for name in ("plans", "suites"):
        (tmp_path / name).mkdir()
    monkeypatch.setattr(catalogue, "_FOLDER", tmp_path)
    return tmp_path


@pytest.fixture
def copy(shelf: Path) -> Path:
    """The catalogue of the package, to add something to it or to break it."""
    for name in ("plans", "suites"):
        shutil.copytree(PACKAGE / name, shelf / name, dirs_exist_ok=True)
    return shelf
