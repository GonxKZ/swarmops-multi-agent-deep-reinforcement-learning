"""What is wrong in the catalogue, for `swarmops maps check`.

It reads every file that there is, so whatever somebody adds is checked from then on.
"""

import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from itertools import combinations
from typing import Final

from swarmops.contracts.evaluation import Suite
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Batch
from swarmops.maps import catalogue, sets
from swarmops.maps.catalogue import Plan
from swarmops.maps.checks import check_plan, skeleton
from swarmops.maps.generator import BlockPlan
from swarmops.simulators import limits

NUMBERS: Final = {  # the warehouses of each split
    "train": range(2_000_000),
    "validation": range(2_000_000, 3_000_000),
    "calibration": range(2_000_000, 3_000_000),
    "test": range(3_000_000, 4_000_000),
    "demo": range(4_000_000, 5_000_000),
}
_NAME: Final = re.compile("[a-z0-9][a-z0-9-]*")


def problems() -> Iterator[str]:
    """One line for each. The sets of plans are drawn again, and so are their suites, to compare them with the files."""
    found = catalogue.texts()
    for path, text in sets.files().items():
        if found.get(path) != text:
            yield f"{path} is not what `swarmops maps build` writes"

    plans, floors, suites = dict[str, Plan](), dict[str, WarehouseMap](), list[Suite]()
    yield from _read_plans(plans, floors)
    if not plans:
        return  # without them there is nothing to say about the suites
    yield from _misnamed("suite", catalogue.names("suites"))
    for name in catalogue.names("suites"):
        try:
            suites.append(catalogue.load_suite(name))
        except ValueError as error:
            yield f"suite {name!r}: {error}"
    for suite in suites:
        yield from (f"suite {suite.name!r}: {problem}" for problem in _alone(suite, plans, floors))
    yield from _together(suites, floors)


def _read_plans(plans: dict[str, Plan], floors: dict[str, WarehouseMap]) -> Iterator[str]:
    """Put in both those that can be read, and say what is wrong with the others and with those that nobody can play."""
    try:
        written = catalogue.written_plans()
    except ValueError as error:
        yield str(error)
        return
    yield from _misnamed("plan", written)
    for name, about in written.items():
        try:
            plans[name] = plan = catalogue.parse_plan(about)
        except ValueError as error:
            yield f"plan {name!r}: {error}"
            continue
        try:
            floors[name] = floor = plan.build(name)
            check_plan(floor)
        except ValueError as error:  # it already says which map it is
            yield str(error)


def _misnamed(kind: str, names: Iterable[str]) -> Iterator[str]:
    """The folder with the results of a suite is called like it, and both names go to the files and to the screen."""
    for name in names:
        if not _NAME.fullmatch(name):
            yield f"{kind} {name!r} is not a name for a file: use lowercase letters, digits and dashes"


def _alone(suite: Suite, plans: Mapping[str, Plan], floors: Mapping[str, WarehouseMap]) -> Iterator[str]:
    """What can be seen in a suite without looking at the others."""
    for name, fingerprint in zip(suite.maps, suite.fingerprints, strict=True):
        if name not in floors:
            yield f"{name!r} is not one of the plans that can be read"
            continue
        if (now := floors[name].fingerprint) != fingerprint:
            yield f"plan {name!r} is not the one that it was made with; its fingerprint is now {now}"
        plan = plans[name]
        if suite.split in {"train", "validation"} and isinstance(plan, BlockPlan) and plan.group in sets.RESERVED:
            columns, rows = plan.group
            yield f"plan {name!r} has {columns} columns and {rows} rows of blocks, and those are kept for the tests"
    numbers, own = _numbers(suite), NUMBERS[suite.split]
    if numbers[0] not in own or numbers[-1] not in own:
        yield (
            f"it uses the warehouses from {numbers[0]:,} to {numbers[-1]:,}, and those of split {suite.split!r} go from"
            f" {own[0]:,} to {own[-1]:,}"
        )
    if playable := [floors[name] for name in suite.maps if name in floors]:
        try:
            limits.check(suite.rules, Batch(len(numbers), suite.first_env, suite.seed, suite.demand_seed), playable)
        except ValueError as error:
            yield str(error)


def _together(suites: Sequence[Suite], floors: Mapping[str, WarehouseMap]) -> Iterator[str]:
    """What can only be seen between suites: a plan that is in two splits, and a scenario that is in two suites."""
    homes: dict[object, dict[str, str]] = {}
    for suite in suites:
        if suite.split in {"train", "validation", "test"}:
            for name in filter(floors.__contains__, suite.maps):
                home = f"{name!r} of the {suite.split} suite {suite.name!r}"
                homes.setdefault(skeleton(floors[name]), {})[suite.split] = home
    for splits in homes.values():
        if len(splits) > 1:
            yield f"these have the same blocks, perhaps turned or in a mirror: {' and '.join(splits.values())}"
    for one, other in combinations(suites, 2):
        shared = range(max(one.first_env, other.first_env), min(_numbers(one).stop, _numbers(other).stop))
        if shared and (one.seed == other.seed or one.demand_seed == other.demand_seed):
            yield f"suites {one.name!r} and {other.name!r} share draws, from warehouse {shared[0]:,}: move one of them"


def _numbers(suite: Suite) -> range:
    return range(suite.first_env, suite.first_env + suite.episodes_per_map * len(suite.maps))
