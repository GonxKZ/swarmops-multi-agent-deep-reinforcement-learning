"""The closed sets: which plans there are in each one, and by which rules every suite plays them.

`swarmops maps build` writes them in `plans/` and `suites/`. They were fixed before anything was trained: whoever
changes one here cannot compare with the results that it already had.
"""

import json
from collections import deque
from collections.abc import Iterable, Iterator, Mapping
from functools import cache
from itertools import count, product
from typing import Any, Final

from swarmops.contracts.evaluation import Split, Suite
from swarmops.contracts.grid import Cell
from swarmops.contracts.simulation import Energy, Rules
from swarmops.maps.checks import check_plan, skeleton
from swarmops.maps.generator import BlockPlan, shuffled

type Group = tuple[int, int]  # columns and rows of blocks

# Of the plans as big as those of the training, 88 % have two columns of blocks. That is why the sets are filled by
# groups. KNOWN has plans for all of them, and RESERVED only for half of `test-family`. The groups that are not here do
# not reach ten plans each, and all of theirs go to `train`.
KNOWN: Final[tuple[Group, ...]] = ((2, 4), (2, 3), (3, 2))
RESERVED: Final[tuple[Group, ...]] = ((2, 2), (3, 3), (4, 2))

_SMALL: Final = (range(72, 89), 32)  # cells of aisle, and shelves or more, of the plans for 12 robots
_LARGE: Final = (range(144, 177), 64)  # of those for 24 and 32
_RWARE: Final = {
    f"rware-{size}": BlockPlan(columns=columns, heights=(8,) * rows, gap=True)
    for size, columns, rows in (("tiny", 3, 1), ("small", 3, 2), ("medium", 5, 2), ("large", 5, 3))
}
_NO_LIMIT: Final = 1_000_000  # warehouses that a training may use: their numbers go from 0 to 999,999


def family(cells: range, shelves: int) -> dict[Group, list[BlockPlan]]:
    """All the plans with that many cells of aisle and those shelves or more, by group.

    They have stations at one side, and neither gap, chargers, pillars nor missing blocks.
    """
    found: dict[Group, list[BlockPlan]] = {}
    for columns, aisle, rows in product(range(2, 8), (1, 2), range(1, 5)):
        for heights in product(range(2, 9), repeat=rows):
            plan = BlockPlan(columns=columns, heights=heights, aisle=aisle)
            (height, width), stored = plan.shape, 2 * columns * sum(heights)
            if stored >= shelves and height * width - stored in cells:
                found.setdefault(plan.group, []).extend(plan.model_copy(update={"stations": n}) for n in (2, 3, 4))
    return found


class _Dealer:
    """Shares the plans out. All those with the same skeleton go to the same set, and only the sets of the training may
    have more than one of them."""

    def __init__(self) -> None:
        self._homes: dict[object, str] = {}  # the set that has each skeleton

    def take(self, name: str, many: int, groups: Iterable[Iterator[BlockPlan]]) -> list[BlockPlan]:
        """By turns, a plan of each group. One that runs out loses its turn."""
        chosen, waiting = list[BlockPlan](), deque(self._free(name, plans) for plans in groups)
        while waiting and len(chosen) < many:
            group = waiting.popleft()
            plan = next(group, None)
            if plan is not None:
                chosen.append(plan)
                waiting.append(group)
        return chosen

    def _free(self, name: str, plans: Iterator[BlockPlan]) -> Iterator[BlockPlan]:
        for plan in plans:
            bones = skeleton(plan.build("candidate"))
            if bones not in self._homes or (self._homes[bones] == name and name.startswith("train")):
                self._homes[bones] = name
                yield plan


def draw() -> dict[str, dict[str, BlockPlan]]:
    """Every set of plans, by the name of its file and that of the plan."""
    dealer = _Dealer()
    small = {group: iter(shuffled(plans, key=_written)) for group, plans in family(*_SMALL).items()}
    known = [small[group] for group in KNOWN]
    rare = [small[group] for group in sorted(small.keys() - {*KNOWN, *RESERVED})]
    sets = {
        "test-family": dealer.take("test-family", 16, known)
        + dealer.take("test-family", 16, [small[group] for group in RESERVED]),
        "validation": dealer.take("validation", 16, known),
        "train": dealer.take("train", 128, known + rare),
    }

    large = {group: plans for group, plans in family(*_LARGE).items() if group not in RESERVED}
    first = sorted(large, key=lambda group: (-len(large[group]), group))  # those with more plans
    groups = [iter(shuffled(large[group], key=_written)) for group in first]
    for name, many in (("test-large", 8), ("test-dense", 8), ("validation-dense", 4), ("train-dense", 16)):
        sets[name] = dealer.take(name, many, groups)

    tight, seeds = family(range(40, 89), 32), count()  # what is left out makes more room
    sets["test-shape"] = dealer.take("test-shape", 8, [_broken(tight[group], seeds) for group in KNOWN])

    sets["battery"] = [
        plan.model_copy(update={"chargers": min(4, plan.shape[1] - plan.stations)}) for plan in sets["validation"][:8]
    ]
    return {"rware": _RWARE} | {
        name: {f"{name}-{number:03}": plan for number, plan in enumerate(plans)} for name, plans in sets.items()
    }


def _broken(plans: Iterable[BlockPlan], seeds: Iterator[int]) -> Iterator[BlockPlan]:
    """With stations at both sides, and in each plan other blocks left out and other pillars."""
    cells, shelves = _SMALL
    for plan in shuffled(plans, key=_written):
        seed = next(seeds)
        odd = {"two_sided": True, "missing": 1 + seed % 2, "pillars": 2 + seed % 3, "seed": seed}
        changed = plan.model_copy(update=odd)
        floor = changed.build("candidate")
        try:
            check_plan(floor)
        except ValueError:
            continue
        if floor.aisle_cells in cells and int((floor.flags == Cell.STORAGE).sum()) >= shelves:
            yield changed


def suites(sets: Mapping[str, Mapping[str, BlockPlan]]) -> list[Suite]:
    """Who plays what. The number of its first warehouse says what a suite is for; `docs/mapas.md` has the table."""
    floors = {name: plan.build(name) for plans in sets.values() for name, plan in plans.items()}

    def suite(  # noqa: PLR0913, PLR0917 - they are the columns of the table below
        name: str,
        split: Split,
        maps: Iterable[str],
        robots: int,
        scenarios: int,
        first_env: int,
        seed: int = 0,
        **rules: Any,
    ) -> Suite:
        plans = tuple(maps)
        return Suite(
            name=name,
            split=split,
            maps=plans,
            fingerprints=tuple(floors[plan].fingerprint for plan in plans),
            rules=Rules.model_validate({"robots": robots, "open_orders": robots} | rules),
            episodes_per_map=scenarios // len(plans),
            first_env=first_env,
            seed=seed,
            demand_seed=seed,
        )

    names = {name: list(plans) for name, plans in sets.items()}
    train, dense, validation = names["train"], names["train-dense"], names["validation"]
    again = [name for name in train if sets["train"][name].group in KNOWN][:32]
    wide = next(name for name in names["test-dense"] if (floors[name].flags == Cell.STORAGE).sum() >= 96)
    faulty: dict[str, Any] = {"following": False, "fault_probability": 0.002, "fault_steps": 20, "sensor_dropout": 0.05}
    return [
        # They all count from 0, so each one has a seed of its own
        suite("train", "train", train, 12, _NO_LIMIT, 0, 1),
        suite("train-one", "train", train[:1], 12, _NO_LIMIT, 0, 2),
        suite("train-dense", "train", dense, 32, _NO_LIMIT, 0, 3),
        suite("train-dense-04", "train", dense, 4, _NO_LIMIT, 0, 4),
        suite("train-dense-08", "train", dense, 8, _NO_LIMIT, 0, 5),
        suite("train-dense-16", "train", dense, 16, _NO_LIMIT, 0, 6),
        suite("train-maps", "train", again, 12, 320, 1_000_000),
        suite("validation", "validation", validation, 12, 32, 2_000_000),
        suite("validation-dense", "validation", names["validation-dense"], 32, 32, 2_001_000),
        suite("tune-tiny-4", "validation", ["rware-tiny"], 4, 32, 2_002_000, reissue_lifted=True),
        suite("battery", "validation", names["battery"], 12, 80, 2_003_000, energy=Energy(capacity=600)),
        suite("faults", "validation", validation[:8], 12, 80, 2_004_000, **faulty),
        # From 2,005,000 to 2,007,999 there is room for `open-50`, `open-80` and `open-95`. They are files of their own,
        # because their pace is a share of what the planner delivers, and somebody has to measure that first.
        *(
            suite(
                name, "calibration", [f"rware-{size}"], robots, 320, first_env, open_orders=orders, reissue_lifted=True
            )
            for name, size, robots, orders, first_env in (
                ("rware-tiny-2", "tiny", 2, 2, 2_010_000),
                ("rware-tiny-2-hard", "tiny", 2, 1, 2_011_000),
                ("rware-tiny-4", "tiny", 4, 4, 2_012_000),
                ("rware-tiny-4-hard", "tiny", 4, 2, 2_013_000),
                ("rware-small-4", "small", 4, 4, 2_014_000),
                ("rware-small-4-hard", "small", 4, 2, 2_015_000),
            )
        ),
        *(
            suite(f"fixed-orders-{n:02}", "calibration", ["rware-small"], n, 20, 2_020_000 + 1000 * n, open_orders=24)
            for n in (1, *range(4, 49, 4))
        ),
        suite("test-family", "test", names["test-family"], 12, 320, 3_000_000),
        suite("test-large", "test", names["test-large"], 24, 320, 3_001_000),
        suite("test-shape", "test", names["test-shape"], 12, 320, 3_002_000),
        suite("test-dense", "test", names["test-dense"], 32, 320, 3_003_000),
        suite("test-dense-08", "test", names["test-dense"], 8, 320, 3_004_000),
        *(suite(f"scale-{n:02}", "test", [wide], n, 20, 3_010_000 + 1000 * n) for n in (4, 8, 16, 24, 32, 40, 48)),
    ]


@cache
def files() -> Mapping[str, str]:
    """What `swarmops maps build` writes: the text of each file, by its path inside `swarmops/maps`."""
    sets = draw()
    note = "# Written by `swarmops maps build`, from what swarmops/maps/sets.py says.\n"
    plans = {
        f"plans/{name}.toml": note + "".join(f"{plan} = {_written(blocks)}\n" for plan, blocks in found.items())
        for name, found in sets.items()
    }
    return plans | {f"suites/{suite.name}.toml": note + _text(suite) for suite in suites(sets)}


def _written(plan: BlockPlan) -> str:
    """The line of a plan in its file, without the defaults. Its hash gives the order in which the plans are drawn."""
    said = plan.model_dump(mode="json", exclude_defaults=True)
    return "{ " + ", ".join(f"{key} = {_toml(value)}" for key, value in said.items()) + " }"


def _text(suite: Suite) -> str:
    """The file of a suite. All the rules are written, so that a new default does not change what was already played."""
    said = suite.model_dump(mode="json", exclude={"name", "rules"})
    rules = suite.rules.model_dump(mode="json", exclude_none=True)
    energy = rules.pop("energy")
    lines = [f"{key} = {_toml(value)}" for key, value in said.items()]
    for title, table in (("rules", rules), ("rules.energy", energy)):
        lines += ["", f"[{title}]", *(f"{key} = {_toml(value)}" for key, value in table.items())]
    return "\n".join(lines) + "\n"


def _toml(value: object) -> str:
    """What these files need is written as in JSON, but for the long lists and the long numbers, which can be read."""
    if type(value) is int:
        return f"{value:_}"
    return json.dumps(value, indent=2 if isinstance(value, list) and isinstance(value[0], str) else None)
