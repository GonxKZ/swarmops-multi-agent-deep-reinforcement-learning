"""Where a result comes from. A wrong answer here would sign it with code that did not produce it."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from swarmops import provenance
from swarmops.provenance import Environment, describe


def git(folder: Path, *arguments: str) -> str:
    identity = ("-c", "user.name=Somebody", "-c", "user.email=somebody@example.org", "-c", "commit.gpgsign=false")
    options = ("-c", "core.hooksPath=/dev/null", *identity)
    order = ["git", *options, *arguments]
    return subprocess.run(order, cwd=folder, check=True, capture_output=True, text=True).stdout.strip()  # noqa: S603


@pytest.fixture
def clone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repository with one commit, from which the package seems to be loaded."""
    module = tmp_path / "src" / "swarmops" / "provenance.py"
    module.parent.mkdir(parents=True)
    module.write_text("first\n")
    (tmp_path / ".gitignore").write_text(".venv/\n")
    git(tmp_path, "init", "--quiet")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "--quiet", "--message", "build: start")
    monkeypatch.setattr(provenance, "__file__", str(module))
    return tmp_path


def test_a_clean_clone_says_its_commit(clone: Path) -> None:
    here = describe()
    assert (here.commit, here.dirty) == (git(clone, "rev-parse", "HEAD"), False)


@pytest.mark.parametrize("name", ["src/swarmops/provenance.py", "src/swarmops/new.py", "cpp/core/new.cpp", "uv.lock"])
def test_code_without_a_commit_makes_it_dirty(clone: Path, name: str) -> None:
    (clone / name).parent.mkdir(parents=True, exist_ok=True)
    (clone / name).write_text("second\n")
    assert describe().dirty


def test_the_results_themselves_do_not_make_it_dirty(clone: Path) -> None:
    (clone / "results").mkdir()
    (clone / "results" / "episodes.jsonl").write_text("{}\n")
    assert not describe().dirty


def test_an_installed_package_does_not_take_the_commit_of_the_folder_where_it_is(
    clone: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    installed = clone / ".venv" / "swarmops" / "provenance.py"
    installed.parent.mkdir(parents=True)
    installed.write_text("first\n")
    monkeypatch.setattr(provenance, "__file__", str(installed))
    here = describe()
    assert (here.commit, here.dirty) == ("unknown", True)


@pytest.mark.usefixtures("clone")
@pytest.mark.parametrize("path", ["", "/nonexistent"])
def test_without_git_nothing_is_known(monkeypatch: pytest.MonkeyPatch, path: str) -> None:
    monkeypatch.setenv("PATH", path)
    here = describe()
    assert (here.commit, here.dirty) == ("unknown", True)


def test_it_tells_what_ran_and_on_what() -> None:
    here = describe()
    assert here.python == ".".join(map(str, sys.version_info[:3]))
    assert here.versions["numpy"] == np.__version__
    assert {"numpy", "pydantic", "scipy"} <= here.versions.keys()
    assert here.cpu
    assert here.cpu_mhz is None or 100 < here.cpu_mhz < 10_000
    assert "-O3" in here.compiler
    assert Environment.model_validate_json(here.model_dump_json()) == here


def test_the_graphics_card_only_counts_when_pytorch_is_in_use(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    assert describe().gpu is None
    cards = SimpleNamespace(is_available=lambda: True, get_device_name=lambda: "Some card")
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cards))
    assert (describe().gpu or "").startswith("Some card, driver ")
