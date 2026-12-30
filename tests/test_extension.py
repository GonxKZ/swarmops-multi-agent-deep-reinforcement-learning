"""Adding a component is adding a file, and adding a native module is adding a folder. Nobody edits anything else."""

import os
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

ROOT = Path(__file__).parents[1]
BATTERY = "tests/contracts/test_dispatchers.py"

DISPATCHERS = '''
from swarmops.contracts.config import Strict
from swarmops.contracts.grid import Task
from swarmops.dispatchers import DISPATCHERS
from swarmops.dispatchers.nearest import Nearest

DISPATCHERS.add("another", Strict)(Nearest)


@DISPATCHERS.add("flock", Strict)
class Flock(Nearest):
    """Everybody goes for the same shelf."""

    def assign(self, simulator, goals):
        super().assign(simulator, goals)
        going = goals.task == Task.FETCH
        goals.cell[going] = goals.cell[going][:1]
'''
CONTROLLER = '''
import numpy as np

from swarmops.contracts.config import Strict
from swarmops.controllers import CONTROLLERS
from swarmops.controllers.uncoordinated import Uncoordinated


@CONTROLLERS.add("careless", Strict)
class Careless(Uncoordinated):
    """Its random numbers have no seed: no episode comes out twice."""

    def act(self, simulator, step, goals, actions):
        actions[:] = np.random.default_rng().integers(0, 5, actions.shape)
'''
MODULE = """
#include <pybind11/pybind11.h>

#include "swarmops/grid.hpp"

PYBIND11_MODULE(_extra, m) {
  m.def("none", [] { return int{swarmops::kNone}; });
}
"""


@pytest.fixture
def clone() -> Iterator[Path]:
    """A copy of the repository. The temporary folder of the system may be in memory, and an environment is large."""
    (ROOT / "build").mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="clone-", dir=ROOT / "build") as folder:
        ignored = shutil.ignore_patterns(".*", "build", "__pycache__", "node_modules", "data", "runs")
        shutil.copytree(ROOT, folder, ignore=ignored, dirs_exist_ok=True)
        yield Path(folder)


def uv(folder: Path, *command: str, expected: int = 0) -> str:
    """What it prints, once it has ended as expected. It knows nothing of the environment that runs this test."""
    clean = {name: value for name, value in os.environ.items() if not name.startswith(("VIRTUAL_ENV", "PYTEST"))}
    ended = subprocess.run(  # noqa: S603
        ["uv", *command],  # noqa: S607 - wherever it is installed
        cwd=folder,
        env=clean,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    assert ended.returncode == expected, ended.stdout + ended.stderr
    return ended.stdout


@pytest.mark.slow
def test_a_file_is_a_component_and_a_folder_is_a_module(clone: Path) -> None:
    uv(clone, "sync", "--locked")
    package, run = clone / "src" / "swarmops", ("run", "--no-sync")  # from here on, what is installed is not touched

    (package / "dispatchers" / "mine.py").write_text(DISPATCHERS)
    listed = uv(clone, *run, "swarmops", "components")
    assert {"another", "flock"} <= set(listed.split())
    collected = uv(clone, *run, "pytest", "--collect-only", "--quiet", BATTERY).splitlines()
    battery = {name for name in collected if "[nearest]" in name}
    assert battery
    assert {name.replace("nearest", "another") for name in battery} <= set(collected)
    uv(clone, *run, "pytest", "--quiet", "-k", "another", BATTERY)
    assert "test_two_robots_never_go_for_the_same_thing" in uv(
        clone, *run, "pytest", "--quiet", "-k", "flock", BATTERY, expected=1
    )

    (package / "controllers" / "mine.py").write_text(CONTROLLER)
    assert "another episode" in uv(clone, *run, "swarmops", "demo", "--controller", "careless", expected=1)

    folder = clone / "cpp" / "extra"
    (folder / "bind").mkdir(parents=True)
    (folder / "bind" / "module.cpp").write_text(MODULE)
    (folder / "CMakeLists.txt").write_text("swarmops_module(_extra bind/module.cpp swarmops_core)\n")
    uv(clone, "sync", "--locked")
    asked = "from swarmops import _extra; print(_extra.none())"
    assert uv(clone, *run, "python", "-c", asked).strip() == "65535"
