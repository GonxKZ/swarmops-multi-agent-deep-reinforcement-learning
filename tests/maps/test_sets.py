"""The closed sets as they are in the repository: how big their plans are, and that nobody has seen those of a test."""

import re
from collections import Counter
from fnmatch import fnmatchcase
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from swarmops.contracts.evaluation import Suite
from swarmops.contracts.grid import Cell
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Rules
from swarmops.maps.catalogue import load_map, load_plans, load_suite, names
from swarmops.maps.checks import check_plan, skeleton
from swarmops.maps.generator import BlockPlan
from swarmops.maps.sets import KNOWN, RESERVED, family, files

SMALL, LARGE = range(72, 89), range(144, 177)  # cells of aisle
# Section 10 of the design: plans, robots, scenarios, and the size of every plan in cells of aisle and shelves
SETS: dict[str, tuple[int, int, int, range, int]] = {
    "train": (128, 12, 999_936, SMALL, 32),
    "train-one": (1, 12, 1_000_000, SMALL, 32),
    "train-maps": (32, 12, 320, SMALL, 32),
    "validation": (16, 12, 32, SMALL, 32),
    "test-family": (32, 12, 320, SMALL, 32),
    "test-shape": (8, 12, 320, SMALL, 32),
    "test-large": (8, 24, 320, LARGE, 48),
    "train-dense": (16, 32, 1_000_000, LARGE, 64),
    "train-dense-04": (16, 4, 1_000_000, LARGE, 64),
    "train-dense-08": (16, 8, 1_000_000, LARGE, 64),
    "train-dense-16": (16, 16, 1_000_000, LARGE, 64),
    "validation-dense": (4, 32, 32, LARGE, 64),
    "test-dense": (8, 32, 320, LARGE, 64),
    "test-dense-08": (8, 8, 320, LARGE, 64),
    "battery": (8, 12, 80, SMALL, 32),
    "faults": (8, 12, 80, SMALL, 32),
} | {f"scale-{robots:02}": (1, robots, 20, LARGE, 96) for robots in (4, 8, 16, 24, 32, 40, 48)}
APART = (
    "train",
    "validation",
    "test-family",
    "test-large",
    "test-shape",
    "train-dense",
    "validation-dense",
    "test-dense",
)


def maps_of(suite: str) -> list[WarehouseMap]:
    maps = load_suite(suite).maps
    return [plan.build(name) for name, plan in zip(maps, load_plans(maps), strict=True)]


def blocks_of(suite: str) -> list[BlockPlan]:
    plans = load_plans(load_suite(suite).maps)
    blocks = [plan for plan in plans if isinstance(plan, BlockPlan)]
    assert len(blocks) == len(plans)
    return blocks


def numbers(suite: Suite) -> range:
    return range(suite.first_env, suite.first_env + suite.episodes_per_map * len(suite.maps))


@pytest.mark.parametrize("name", SETS)
def test_every_set_has_the_plans_the_robots_and_the_density_that_were_decided(name: str) -> None:
    plans, robots, scenarios, cells, shelves = SETS[name]
    suite, floors = load_suite(name), maps_of(name)
    assert (len(floors), suite.rules.robots, len(numbers(suite))) == (plans, robots, scenarios)
    assert suite.rules.open_orders == robots
    for floor in floors:
        check_plan(floor)
        assert floor.aisle_cells in cells, floor.name
        assert int((floor.flags == Cell.STORAGE).sum()) >= max(shelves, 2 * robots), floor.name


def test_no_plan_is_twice_in_the_sets_not_even_turned_or_in_a_mirror() -> None:
    seen = set[tuple[tuple[int, ...], bytes]]()
    for floor in (floor for suite in APART for floor in maps_of(suite)):
        ways = [np.rot90(side, turns) for side in (floor.flags, np.fliplr(floor.flags)) for turns in range(4)]
        same = {(way.shape, way.tobytes()) for way in ways}
        assert not same & seen, floor.name
        seen |= same


def test_the_same_blocks_are_not_in_two_sets_with_more_or_fewer_stations() -> None:
    """And they are not twice in a set where something is measured: they would count as two plans."""
    homes: dict[object, str] = {}
    for suite in APART:
        found = {skeleton(floor) for floor in maps_of(suite)}
        assert {homes.setdefault(blocks, suite) for blocks in found} == {suite}
        assert suite.startswith("train") or len(found) == len(load_suite(suite).maps)


def test_the_reserved_groups_are_only_half_of_the_main_test() -> None:
    groups = {suite: [plan.group for plan in blocks_of(suite)] for suite in APART}
    half = groups.pop("test-family")
    assert set(half[:16]) == set(KNOWN)
    assert set(half[16:]) == set(RESERVED) == {(2, 2), (3, 3), (4, 2)}
    assert not any(set(found) & set(RESERVED) for found in groups.values())
    assert set(groups["validation"]) == set(groups["test-shape"]) == set(KNOWN) == {(2, 3), (2, 4), (3, 2)}


def test_the_draw_goes_by_groups_because_nearly_all_the_plans_have_two_columns() -> None:
    sizes = {group: len(plans) for group, plans in family(SMALL, 32).items()}
    assert sum(sizes.values()) == 1716
    assert sum(size for (columns, _), size in sizes.items() if columns == 2) == 1515
    assert sum(sizes[group] for group in RESERVED) == 114
    rare = {group: size for group, size in sizes.items() if group not in {*KNOWN, *RESERVED}}
    assert sum(rare.values()) == 27
    assert max(rare.values()) < 10
    train = Counter(plan.group for plan in blocks_of("train"))
    assert {group: train[group] for group in rare} == rare  # all of them
    assert sorted(train[group] for group in KNOWN) == [33, 34, 34]


def test_the_plans_of_other_shape_have_all_that_the_others_do_not() -> None:
    for plan in blocks_of("test-shape"):
        assert plan.two_sided
        assert plan.missing
        assert plan.pillars
    for suite in set(APART) - {"test-shape"}:
        for plan in blocks_of(suite):
            assert plan == BlockPlan(**plan.model_dump(include={"columns", "heights", "aisle", "stations"}))


def test_each_plan_of_other_shape_is_broken_somewhere_else() -> None:
    walls = [
        {(row, column) for row, column in np.argwhere(floor.flags == Cell.WALL).tolist()}
        for floor in maps_of("test-shape")
    ]
    assert all(one != other for one, other in combinations(walls, 2))
    assert not walls[0].intersection(*walls[1:])


def test_what_repeats_plans_changes_the_draws() -> None:
    train = load_suite("train")
    assert load_suite("train-one").maps == train.maps[:1]
    again = load_suite("train-maps")
    assert set(again.maps) < set(train.maps)
    assert {plan.group for plan in blocks_of("train-maps")} == set(KNOWN)  # those of the first half of `test-family`
    assert load_suite("faults").maps == load_suite("validation").maps[:8]
    assert load_suite("test-dense-08").maps == load_suite("test-dense").maps
    assert load_suite("tune-tiny-4").maps == load_suite("rware-tiny-4").maps
    for robots in ("04", "08", "16"):
        assert load_suite(f"train-dense-{robots}").maps == load_suite("train-dense").maps


def test_no_scenario_is_in_two_suites() -> None:
    """Two suites may count their warehouses from the same number only if they take their draws from other seeds."""
    suites = [load_suite(name) for name in names("suites")]
    for number, one in enumerate(suites):
        for other in suites[:number]:
            shared = range(max(numbers(one)[0], numbers(other)[0]), min(numbers(one)[-1], numbers(other)[-1]) + 1)
            assert not shared or (one.seed != other.seed and one.demand_seed != other.demand_seed), (one, other)


def test_the_first_plan_of_a_suite_is_that_of_its_first_scenario() -> None:
    for suite in map(load_suite, names("suites")):
        assert suite.first_env % len(suite.maps) == 0, suite.name


def test_the_battery_needs_chargers_and_uses_the_plans_of_the_validation() -> None:
    battery, bare = maps_of("battery"), maps_of("validation")[:8]
    assert [skeleton(floor) for floor in battery] == [skeleton(floor) for floor in bare]
    assert all(int((floor.flags == Cell.CHARGER).sum()) >= 3 for floor in battery)
    energy = load_suite("battery").rules.energy
    # There and back with a shelf and without one, from corner to corner and with four turns each time
    worst = max(sum(floor.flags.shape) for floor in battery)
    assert energy.capacity > 2 * worst * (energy.move + energy.move_loaded) + 16 * energy.turn


def test_the_faults_change_what_a_robot_sees_and_does() -> None:
    rules = load_suite("faults").rules
    assert not rules.following
    assert min(rules.fault_probability, rules.sensor_dropout) > 0
    assert rules.fault_steps > 1


@pytest.mark.parametrize("size", ["tiny", "small", "medium", "large"])
def test_the_plans_of_rware_are_in_the_catalogue(rware_maps: dict[str, WarehouseMap], size: str) -> None:
    assert load_map(f"rware-{size}").rows == rware_maps[size].rows


@pytest.mark.parametrize(
    ("name", "size", "robots", "orders"),
    [
        ("rware-tiny-2", "tiny", 2, 2),
        ("rware-tiny-2-hard", "tiny", 2, 1),
        ("rware-tiny-4", "tiny", 4, 4),
        ("rware-tiny-4-hard", "tiny", 4, 2),
        ("rware-small-4", "small", 4, 4),
        ("rware-small-4-hard", "small", 4, 2),
        ("tune-tiny-4", "tiny", 4, 4),
    ],
)
def test_the_suites_of_rware_keep_its_rules(name: str, size: str, robots: int, orders: int) -> None:
    suite = load_suite(name)
    assert suite.maps == (f"rware-{size}",)
    assert suite.rules == Rules(robots=robots, open_orders=orders, reissue_lifted=True)
    assert (suite.split, len(numbers(suite))) == (("validation", 32) if name == "tune-tiny-4" else ("calibration", 320))


def test_a_shelf_in_the_air_is_only_asked_for_with_the_rules_of_rware() -> None:
    lifted = {name for name in names("suites") if load_suite(name).rules.reissue_lifted}
    assert lifted == {name for name in names("suites") if name.startswith("rware-")} | {"tune-tiny-4"}


def test_the_congestion_is_measured_with_the_same_orders_for_any_number_of_robots() -> None:
    fleets = {name: load_suite(name) for name in names("suites") if name.startswith("fixed-orders-")}
    assert [suite.rules.robots for suite in fleets.values()] == [1, *range(4, 49, 4)]
    for name, suite in fleets.items():
        assert name == f"fixed-orders-{suite.rules.robots:02}"
        assert suite.rules == Rules(robots=suite.rules.robots, open_orders=24)
        assert (suite.maps, suite.split, len(numbers(suite))) == (("rware-small",), "calibration", 20)


def table_of_the_card(name: str) -> list[list[str]]:
    """The cells of one of its tables, without the line of dashes."""
    text = (Path(__file__).parents[2] / "docs" / "fichas" / "mapas.md").read_text(encoding="utf-8")
    lines = text[text.index(f"<!-- {name} -->") : text.index(f"<!-- /{name} -->")].splitlines()
    header, _, *rows = [[cell.strip(" `") for cell in line.strip("|").split("|")] for line in lines if "|" in line]
    return [header, *rows]


def test_the_card_counts_the_groups_of_every_set() -> None:
    header, *rows = table_of_the_card("grupos")
    groups = [tuple(int(n) for n in re.findall(r"\d", cell)) for cell in header[1:]]
    written = {name: dict(zip(groups, cells, strict=True)) for name, *cells in rows}
    assert set(written) == {*APART, "train-maps"}
    for suite, row in written.items():
        found = Counter(plan.group for plan in blocks_of(suite))
        assert {group: int(cell) for group, cell in row.items() if cell} == dict(found), suite


def test_the_card_says_who_plays_every_set_and_how_many_times() -> None:
    waiting = {path.removeprefix("suites/").removesuffix(".toml") for path in files() if path.startswith("suites/")}
    waiting.add("demo")
    for name, plans, robots, scenarios, _ in table_of_the_card("conjuntos")[1:]:
        suites = [load_suite(suite) for suite in sorted(waiting) if fnmatchcase(suite, name)]
        waiting -= {suite.name for suite in suites}
        assert {len(suite.maps) for suite in suites} == {int(plans)}, name
        assert [str(robots) for robots in sorted({suite.rules.robots for suite in suites})] == re.findall(
            r"\d+", robots
        )
        assert {len(numbers(suite)) for suite in suites} == {int(scenarios.replace(".", ""))}, name
    assert not waiting


def test_the_card_counts_the_blocks_that_the_training_sees() -> None:
    text = (Path(__file__).parents[2] / "docs" / "fichas" / "mapas.md").read_text(encoding="utf-8")
    seen = {skeleton(floor) for floor in maps_of("train")}
    assert f"Los 128 planos de `train` salen de {len(seen)} disposiciones de bloques" in text
