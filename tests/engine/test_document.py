"""docs/motor.md does not say anything that nobody has measured or played, and what measures it goes on working."""

import importlib.util
import re
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).parents[2]
DOCUMENT = (ROOT / "docs" / "motor.md").read_text(encoding="utf-8")


def benchmark(name: str) -> Any:
    """One of the programs of benchmarks/engine, which are not in any package."""
    found = importlib.util.spec_from_file_location(name, ROOT / "benchmarks" / "engine" / f"{name}.py")
    assert found is not None
    assert found.loader is not None
    module = importlib.util.module_from_spec(found)
    found.loader.exec_module(module)
    return module


def test_its_numbers_are_those_of_the_results() -> None:
    empty = re.sub(r"(<!-- (\w+) -->\n).*?(?=<!-- end of \2 -->)", r"\1", DOCUMENT, flags=re.DOTALL)
    assert benchmark("tables").filled(empty) == DOCUMENT, "run benchmarks/engine/tables.py"


def test_its_example_runs(capsys: pytest.CaptureFixture[str]) -> None:
    [example] = re.findall(r"^```python\n(.*?)^```$", DOCUMENT, re.MULTILINE | re.DOTALL)
    exec(compile(example, "docs/motor.md", "exec"), {})  # noqa: S102 - it is ours
    assert capsys.readouterr().out.startswith("[")


def test_the_race_with_rware_goes_on_working(monkeypatch: pytest.MonkeyPatch) -> None:
    race = benchmark("against_rware")
    monkeypatch.setattr(race, "SECONDS", 0)  # each one plays once
    monkeypatch.setattr(race, "TURNS", 1)
    monkeypatch.setattr(race, "mhz", lambda: 1000)  # a virtual machine may not say its own
    row = race.compare("tiny", 2)
    assert min(row["RWARE"], row["vector"], row["window"]) > 0
    assert row["clock_mhz"] == [1000, 1000]


def test_the_instructions_of_a_step_add_up() -> None:
    count = benchmark("instructions")
    listing = """
 1,000  ???:swarmops::engine::Engine::step(std::span<unsigned char const, 18446744073709551615ul>, ...) [program]
   990  ???:swarmops::engine::Engine::step(std::span<...>, ...)::{lambda(int, int, int)#1}::operator() [program]
   900  ???:swarmops::engine::play(swarmops::engine::Game const&, ...) [program]
   300  ???:swarmops::engine::settle(swarmops::engine::Game const&, ...) [program]
   100  ???:swarmops::engine::deliver(swarmops::engine::Game const&, ...) [program]
    50  ???:swarmops::engine::count(swarmops::engine::Row<false> const&, ...) [program]
    40  ???:swarmops::engine::report(swarmops::engine::Game const&, ...) [program]
    30  ???:swarmops::engine::observe(swarmops::engine::Game const&, ...) [program]
"""
    counted = count.functions(listing)
    assert counted["step"] == 1000  # with all that it calls, and not only the body of its loop
    shares = count.shares(counted)
    assert sum(shares.values()) == pytest.approx(1.0)
    assert list(shares.items())[:2] == [("obeying, moving, turning and lifting", 0.45), ("conflicts", 0.3)]
