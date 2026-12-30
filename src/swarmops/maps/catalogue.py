"""The plans and the suites that come with the package, one TOML file each."""

import tomllib
from importlib.resources import files
from importlib.resources.abc import Traversable
from typing import Annotated, Final

from pydantic import Field

from swarmops.contracts.config import Strict
from swarmops.contracts.evaluation import Suite
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Batch, Simulator, SimulatorFactory

_FOLDER: Final[Traversable] = files(__package__)


class _Plan(Strict):
    """What the file of a plan says. Its name is that of the file."""

    rows: Annotated[tuple[str, ...], Field(min_length=1)]  # the drawing, with the marks of `contracts.maps.LEGEND`
    seconds_per_step: float = 5.0  # `WarehouseMap` knows its limits


def load_map(name: str) -> WarehouseMap:
    plan = _Plan.model_validate(_read("plans", name))
    return WarehouseMap.from_rows(name, plan.rows, plan.seconds_per_step)


def load_suite(name: str) -> Suite:
    return Suite.model_validate({"name": name} | _read("suites", name))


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
    maps = [load_map(name) for name in suite.maps]
    for floor, fingerprint in zip(maps, suite.fingerprints, strict=True):
        if floor.fingerprint != fingerprint:
            raise ValueError(f"suite {suite.name!r}: map {floor.name!r} is not the one that the suite was made with")
    return factory(suite.rules, Batch(envs, suite.first_env + first, suite.seed, suite.demand_seed, threads), maps)


def _files(kind: str) -> dict[str, Traversable]:
    """By name. Only what is in this list is ever opened, whatever somebody asks for."""
    found = (_FOLDER / kind).iterdir()
    return {file.name.removesuffix(".toml"): file for file in found if file.name.endswith(".toml")}


def _read(kind: str, name: str) -> dict[str, object]:
    known = _files(kind)
    if name not in known:
        raise ValueError(f"{name!r} is not one of the {kind}: {', '.join(sorted(known))}")
    try:
        return tomllib.loads(known[name].read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as error:
        raise ValueError(f"{kind}/{name}.toml: {error}") from error
