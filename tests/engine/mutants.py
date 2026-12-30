"""Six mistakes put into the engine on purpose, one at a time. A test that nobody has seen fail proves nothing: with
each mistake some test has to fail, and this program says which ones. `make mutants` runs it.

The mistakes only exist here. Each one goes into a copy of the sources, which is built and put in front of the tests.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Final, NamedTuple

import pybind11

ROOT: Final = Path(__file__).parents[2]
WORK: Final = ROOT / "build" / "mutants"
SOURCES: Final = ("CMakeLists.txt", "CMakePresets.json", "cmake", "cpp")
TESTS: Final = (
    "tests/simulators/test_drawings.py",
    "tests/simulators/test_rware.py",
    "tests/contracts/test_simulators.py",
    "tests/engine/test_against_reference.py",
)


class Edit(NamedTuple):
    file: str  # inside cpp/engine
    old: str
    new: str


MISTAKES: Final[dict[str, list[Edit]]] = {
    "the shortest line goes first": [
        Edit("src/conflicts.cpp", "return line[one] > line[other];", "return line[one] < line[other];")
    ],
    "two robots go through each other": [Edit("src/conflicts.cpp", "if (length == 2) {", "if (length == 0) {")],
    "only the first of a line advances": [
        Edit("src/conflicts.cpp", "next = game.rules.following ? first[row.cells[next]] : kNone", "next = kNone")
    ],
    "a loaded robot enters where there is a shelf": [
        Edit("src/step.cpp", "} else if (loaded && row.shelf_at[ahead] != kNone) {", "} else if (false) {")
    ],
    "a shelf can be put down in an aisle": [
        Edit("src/step.cpp", "if (row.floor.flags()[at] != cell::kStorage) return;", "")
    ],
    "the border is one cell narrower than the sensor needs": [
        Edit("bind/module.cpp", "{height, width, rules.sensor_range}", "{height, width, rules.sensor_range - 1}"),
        Edit("src/game.cpp", "layout.border == rules.sensor_range", "layout.border == rules.sensor_range - 1"),
    ],
}


def run(*command: str | Path) -> None:
    """Something that has nothing to do with the mistakes. If it fails, nothing that comes later means anything."""
    subprocess.run(command, cwd=WORK, check=True, stdout=subprocess.DEVNULL)  # noqa: S603


def build() -> None:
    options = {
        "SWARMOPS_PYTHON": "ON",
        "SWARMOPS_TESTS": "OFF",
        "CMAKE_COMPILE_WARNING_AS_ERROR": "OFF",  # a mistake can leave something without use
        "Python_EXECUTABLE": sys.executable,
        "pybind11_DIR": pybind11.get_cmake_dir(),
    }
    chosen = [f"-D{name}={value}" for name, value in options.items()]
    run("cmake", "--preset", "release", "-S", "source", "-B", "objects", *chosen)
    run("cmake", "--build", "objects")
    run("cmake", "--install", "objects", "--prefix", "package")


def failures() -> list[str]:
    """The tests that see something wrong in the package that has just been built."""
    environment = os.environ | {"PYTHONPATH": f"{WORK / 'package'}:{ROOT / 'tests'}"}
    where = [sys.executable, "-c", "from swarmops import _engine; print(_engine.__file__)"]
    found = subprocess.run(where, env=environment, check=True, capture_output=True, text=True).stdout  # noqa: S603
    if not found.startswith(str(WORK)):
        raise SystemExit(
            f"the tests would look at {found.strip()}: run `make mutants`, whose environment has no package"
        )
    chosen = ["-k", "native or engine"]  # and not those that play in another simulator
    options = ["-q", "-rf", "-p", "engine.unshrunk", "-p", "no:cacheprovider", "--numprocesses", "auto", *chosen]
    tests = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "pytest", *options, *TESTS],
        cwd=ROOT,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    if tests.returncode not in (0, 1):  # neither all well nor a failure: it could not even run them
        raise SystemExit(tests.stdout + tests.stderr)
    return [line.split(" - ")[0].removeprefix("FAILED ") for line in tests.stdout.splitlines() if line[:7] == "FAILED "]


def main() -> int:
    (WORK / "source").mkdir(parents=True, exist_ok=True)
    for name in SOURCES:
        origin, copy = ROOT / name, WORK / "source" / name
        shutil.copytree(origin, copy, dirs_exist_ok=True) if origin.is_dir() else shutil.copy2(origin, copy)
    shutil.copytree(ROOT / "src" / "swarmops", WORK / "package" / "swarmops", dirs_exist_ok=True)
    build()
    if seen := failures():
        print("without any mistake, these already fail:", *seen, sep="\n  ")
        return 1
    missed = 0
    for mistake, edits in MISTAKES.items():
        files = {WORK / "source" / "cpp" / "engine" / edit.file: edit for edit in edits}
        right = {file: file.read_text() for file in files}
        for file, edit in files.items():
            if right[file].count(edit.old) != 1:
                raise SystemExit(f"{edit.file}: {edit.old!r} is not there once, so nobody knows where the mistake goes")
            file.write_text(right[file].replace(edit.old, edit.new))
        build()
        seen = failures()
        print(f"{mistake}: {len(seen)} tests see it", *seen, sep="\n  ", flush=True)
        missed += not seen
        for file, text in right.items():
            file.write_text(text)
    return int(missed > 0)


if __name__ == "__main__":
    sys.exit(main())
