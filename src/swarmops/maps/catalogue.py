"""The plans and the suites that come with the package, in TOML files. Each one has a file of its own with its name,
and so may a whole set of plans, with a table for each."""

import tomllib
from collections.abc import Iterable, Mapping
from importlib.resources import files
from importlib.resources.abc import Traversable
from itertools import groupby
from pathlib import Path
from typing import Any, Final, Literal

from swarmops.contracts.evaluation import Suite
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Batch, Simulator, SimulatorFactory
from swarmops.maps.generator import BlockPlan, DrawnPlan

type Plan = BlockPlan | DrawnPlan

_FOLDER: Final[Traversable] = files(__package__)


def names(kind: Literal["plans", "suites"]) -> tuple[str, ...]:
    return tuple(sorted(written_plans() if kind == "plans" else _files("suites")))


def load_plans(wanted: Iterable[str]) -> list[Plan]:
    """How each plan is written: a drawing, or the numbers of its blocks."""
    known, found = written_plans(), list[Plan]()
    for name in wanted:
        if name not in known:
            raise ValueError(f"{name!r} is not one of the plans: {_listed(known)}")
        found.append(parse_plan(known[name]))
    return found


def load_map(name: str) -> WarehouseMap:
    return load_plans([name])[0].build(name)


def load_suite(name: str) -> Suite:
    known = _files("suites")
    if name not in known:
        raise ValueError(f"{name!r} is not one of the suites: {_listed(known)}")
    return Suite.model_validate({"name": name} | _read("suites", known[name]))


def open_suite(  # noqa: PLR0913 - four of them say which part, and nearly nobody writes them
    suite: Suite,
    factory: SimulatorFactory,
    *,
    first: int = 0,
    count: int | None = None,
    threads: int = 1,
    final: bool = False,
) -> Simulator:
    """One warehouse per scenario, numbered from `suite.first_env`: once through all the maps, then again.

    It opens `count` scenarios from the one in place `first`, or all that are left. A map that does not match its
    fingerprint is an error, and so is a test suite without `final`: whoever opens one says that nothing will be decided
    with the result.
    """
    total = suite.episodes_per_map * len(suite.maps)
    envs = total - first if count is None else count
    if suite.split == "test" and not final:
        raise ValueError(f"suite {suite.name!r}: a test suite is only opened with `final`, once everything is decided")
    if not (0 <= first < first + envs <= total):
        raise ValueError(f"suite {suite.name!r}: it has {total} scenarios, and not {envs} from number {first}")
    maps = [plan.build(name) for name, plan in zip(suite.maps, load_plans(suite.maps), strict=True)]
    for floor, fingerprint in zip(maps, suite.fingerprints, strict=True):
        if floor.fingerprint != fingerprint:
            raise ValueError(f"suite {suite.name!r}: map {floor.name!r} is not the one that the suite was made with")
    return factory(suite.rules, Batch(envs, suite.first_env + first, suite.seed, suite.demand_seed, threads), maps)


def written_plans() -> dict[str, dict[str, object]]:
    """What the files say about every plan, right or wrong. A file where all the values are tables is a set."""
    found: dict[str, dict[str, object]] = {}
    for name, file in sorted(_files("plans").items()):
        plans: dict[str, Any] = {name: _read("plans", file)}
        if plans[name] and all(isinstance(value, dict) for value in plans[name].values()):
            plans = plans[name]
        for plan, written in plans.items():
            if plan in found:
                raise ValueError(f"plans/{file.name}: there is already another plan called {plan!r}")
            found[plan] = written
    return found


def parse_plan(written: Mapping[str, object]) -> Plan:
    return (BlockPlan if "columns" in written else DrawnPlan).model_validate(written)


def texts() -> dict[str, str]:
    """Every file, by its path inside `swarmops/maps`."""
    return {
        f"{kind}/{file.name}": file.read_bytes().decode(errors="replace")
        for kind in ("plans", "suites")
        for file in _files(kind).values()
    }


def write(files: Mapping[str, str]) -> None:
    """Into the folder where the package is installed, which for whoever works on it is that of the repository."""
    for path, text in files.items():
        Path(str(_FOLDER / path)).write_text(text, encoding="utf-8")


def _files(kind: str) -> dict[str, Traversable]:
    """By name. Only what is in this list is ever opened, whatever somebody asks for."""
    found = (_FOLDER / kind).iterdir()
    return {file.name.removesuffix(".toml"): file for file in found if file.name.endswith(".toml")}


def _read(kind: str, file: Traversable) -> dict[str, object]:
    try:
        return tomllib.loads(file.read_text(encoding="utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
        raise ValueError(f"{kind}/{file.name}: {error}") from error


def _listed(known: Mapping[str, object]) -> str:
    """The names in order, with a single mention for those that only differ in their number."""
    runs = [list(run) for _, run in groupby(sorted(known), key=lambda name: name.rstrip("0123456789"))]
    return ", ".join(run[0] if len(run) == 1 else f"{run[0]} to {run[-1]}" for run in runs)
