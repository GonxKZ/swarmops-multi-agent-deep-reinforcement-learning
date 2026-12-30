"""How many instructions a step of a warehouse takes, and which part of it takes them.

    uv run python benchmarks/engine/instructions.py

Unlike a time, the count does not depend on the clock of the processor nor on what else it is doing. It needs valgrind.
The result goes to results/engine/instructions.json, and `tables.py` takes it from there to docs/motor.md.
"""

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Final, NamedTuple

from swarmops import provenance

ROOT: Final = Path(__file__).parents[2]
BUILD: Final = ROOT / "build" / "instructions"
RESULT: Final = ROOT / "results" / "engine" / "instructions.json"
STEPS: Final = 2000
OUTPUTS: Final = ("nothing", "window", "rware")  # what the caller asks for


class Case(NamedTuple):
    rows: int  # of blocks of shelves, as RWARE counts them
    columns: int
    robots: int
    sensor_range: int = 1

    @property
    def cells(self) -> list[int]:
        return [9 * self.rows + 2, 3 * self.columns + 1]


CASES: Final = (
    Case(1, 3, 2),
    Case(1, 3, 4),
    Case(2, 3, 4),
    Case(2, 5, 8),
    Case(3, 5, 16),
    Case(6, 11, 64),
    Case(6, 11, 64, 5),
)
PROFILED: Final = Case(2, 5, 8)

# callgrind counts from the moment that somebody calls this until it returns. The end of the name matters: inside there
# is a lambda whose name starts in the same way, and going into it would stop the count.
COUNTED: Final = "swarmops::engine::Engine::step(*Outputs const&)"

# The functions that `step` and `play` call, one after another. Each one with all that it calls in its turn.
PARTS: Final = {
    "conflicts": "settle",
    "deliveries": "deliver",
    "totals": "count",
    "events and rewards": "report",
    "what each robot sees": "observe",
}


def run(*command: str | Path) -> str:
    return subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True).stdout  # noqa: S603


def functions(listing: str) -> dict[str, int]:
    """Instructions of each function of the engine, out of what `callgrind_annotate --inclusive=yes` writes."""
    lines = re.findall(r"^ *([\d,]+) .*?swarmops::engine::(?:Engine::)?(\w+)\(", listing, re.MULTILINE)
    return {name: int(number.replace(",", "")) for number, name in reversed(lines)}


def count(case: Case, output: str) -> dict[str, int]:
    """Instructions of all the steps, by function."""
    found = BUILD / f"{'-'.join(map(str, case))}-{output}.callgrind"
    options = [f"--callgrind-out-file={found}", f"--toggle-collect={COUNTED}"]
    program = [BUILD / "cpp/engine/engine_steps", *map(str, case), output, str(STEPS)]
    run("valgrind", "--quiet", "--tool=callgrind", *options, *program)
    counted = functions(run("callgrind_annotate", "--inclusive=yes", "--threshold=100", found))
    if missing := {"step", "play", *PARTS.values()} - counted.keys():
        raise SystemExit(f"nobody has seen {', '.join(sorted(missing))} inside a step: this does not count a game")
    return counted


def shares(counted: dict[str, int]) -> dict[str, float]:
    """What part of a step goes to each thing, the largest first."""
    parts = {part: counted[function] for part, function in PARTS.items()}
    inside = sum(parts[part] for part in ("conflicts", "deliveries", "totals"))
    parts["obeying, moving, turning and lifting"] = counted["play"] - inside
    parts["sharing out the warehouses"] = counted["step"] - counted["play"] - counted["report"] - counted["observe"]
    ordered = sorted(parts.items(), key=lambda part: part[1], reverse=True)
    return {part: round(number / counted["step"], 4) for part, number in ordered}


def main() -> int:
    environment = provenance.describe()
    run("cmake", "--preset", "release", "-B", BUILD)
    run("cmake", "--build", BUILD, "--target", "engine_steps")
    rows: list[dict[str, Any]] = []
    for case in CASES:
        counted = {output: count(case, output)["step"] for output in OUTPUTS}
        per_step = {output: round(number / STEPS) for output, number in counted.items()}
        rows.append({"cells": case.cells, "robots": case.robots, "sensor_range": case.sensor_range, **per_step})
        print(json.dumps(rows[-1]), flush=True)
    profile = {"cells": PROFILED.cells, "robots": PROFILED.robots, "share": shares(count(PROFILED, "window"))}
    print(json.dumps(profile))
    if environment.dirty:
        print("not written: there is code without a commit, and nobody could repeat it")
        return 1
    result = {
        "environment": environment.model_dump(),
        "valgrind": run("valgrind", "--version").strip(),
        "steps": STEPS,
        "instructions_per_step": rows,
        "profile": profile,
    }
    RESULT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
