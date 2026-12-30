"""Plans and suites as the package brings them, and which part of a suite opens each call."""

from importlib.resources import files
from pathlib import Path

import pytest

from swarmops.contracts.evaluation import Suite
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Batch, Rules
from swarmops.maps.catalogue import load_map, load_plans, load_suite, names, open_suite
from swarmops.maps.generator import BlockPlan, DrawnPlan
from swarmops.simulators.reference import Reference

PACKAGE = Path(str(files("swarmops.maps")))


def suite_of(maps: list[WarehouseMap], **changes: object) -> Suite:
    values: dict[str, object] = {
        "name": "three",
        "split": "validation",
        "maps": tuple(floor.name for floor in maps),
        "fingerprints": tuple(floor.fingerprint for floor in maps),
        "rules": Rules(robots=1, open_orders=1, episode_steps=4),
        "episodes_per_map": 4,
        "first_env": 100,
        "seed": 5,
        "demand_seed": 6,
    }
    return Suite.model_validate(values | changes)


@pytest.fixture
def maps(shelf: Path) -> list[WarehouseMap]:
    """Three plans in the catalogue, each of its own size."""
    floors = [WarehouseMap.from_rows(f"plan-{k}", ["XX" + "." * k + "G"]) for k in range(1, 4)]
    for floor in floors:
        (shelf / "plans" / f"{floor.name}.toml").write_text(f"rows = {list(floor.rows)}\n")
    return floors


def test_every_plan_of_the_package_is_a_warehouse() -> None:
    assert all(path.suffix == ".toml" for path in PACKAGE.glob("plans/*"))
    assert len(names("plans")) > len(list(PACKAGE.glob("plans/*")))
    for name, plan in zip(names("plans"), load_plans(names("plans")), strict=True):
        assert plan.build(name).name == name


@pytest.mark.parametrize("path", sorted(PACKAGE.glob("suites/*")), ids=lambda path: path.name)
def test_every_suite_of_the_package_can_be_opened(path: Path) -> None:
    assert path.suffix == ".toml"
    suite = load_suite(path.stem)
    simulator = open_suite(suite, Reference, count=1, final=True)
    assert simulator.batch.first_env == suite.first_env
    assert [floor.name for floor in simulator.maps] == list(suite.maps)


def test_a_plan_is_a_drawing_in_a_file(shelf: Path) -> None:
    (shelf / "plans" / "small.toml").write_text('seconds_per_step = 2.5\nrows = ["X.", ".G"]\n')
    floor = load_map("small")
    assert (floor.name, floor.rows, floor.seconds_per_step) == ("small", ("X.", ".G"), 2.5)


def test_or_the_numbers_that_the_generator_takes(shelf: Path) -> None:
    (shelf / "plans" / "mine.toml").write_text("columns = 2\nheights = [2]\n")
    assert load_plans(["mine"]) == [BlockPlan(columns=2, heights=(2,))]
    assert load_map("mine").rows == (".......", ".XX.XX.", ".XX.XX.", ".......", "..GG...")


def test_a_whole_set_fits_in_a_file_with_a_table_for_each_plan(shelf: Path) -> None:
    (shelf / "plans" / "some.toml").write_text(
        'some-0 = { columns = 2, heights = [2, 3] }\n[some-1]\nrows = ["X.G"]\n[other]\nrows = ["XG"]\n'
    )
    (shelf / "plans" / "alone.toml").write_text('rows = ["X..G"]\n')
    assert names("plans") == ("alone", "other", "some-0", "some-1")
    assert load_plans(["some-1", "some-0"]) == [DrawnPlan(rows=("X.G",)), BlockPlan(columns=2, heights=(2, 3))]
    assert [load_map(name).rows for name in ("other", "alone")] == [("XG",), ("X..G",)]
    with pytest.raises(ValueError, match=r"'some' is not one of the plans: alone, other, some-0 to some-1$"):
        load_map("some")


def test_two_plans_cannot_have_the_same_name(shelf: Path) -> None:
    (shelf / "plans" / "some.toml").write_text('twice = { rows = ["XG"] }\n')
    (shelf / "plans" / "twice.toml").write_text('rows = ["X.G"]\n')
    with pytest.raises(ValueError, match=r"plans/twice.toml: there is already another plan called 'twice'"):
        load_map("twice")


@pytest.mark.parametrize(
    "name", ["missing", "", ".", "..", "../plans/demo", "demo.toml", "/etc/hostname", "*", "demo\0", "DEMO"]
)
def test_only_names_of_the_catalogue_open_a_file(name: str) -> None:
    for load in (load_map, load_suite):
        with pytest.raises(ValueError, match=r"is not one of .*demo"):
            load(name)


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ('rows = ["X.", "G"]', "different length"),
        ('rows = ["X?G"]', "unknown marks"),
        ('rows = ["X.."]', "at least one station"),
        ("rows = []", "rows"),
        ('rows = ["X.G"]\nseconds = 5', "seconds"),
        ('rows = ["X.G"]\nseconds_per_step = 0', "seconds_per_step"),
        ('rows = ["X.G"]\nseconds_per_step = inf', "seconds_per_step"),
        ('rows = "X.G"', "rows"),
        ("rows = [", r"^plans/odd\.toml: "),
        ("", "rows"),
        ("columns = 2\nheights = [2, 20]", "heights"),
        ("columns = 2\nheights = [2]\nrow = 3", "row"),
        ("columns = 2\nheights = [2]\ngap = true", "map 'odd'.*odd number"),
    ],
)
def test_a_wrong_plan_says_what_is_wrong(shelf: Path, text: str, reason: str) -> None:
    (shelf / "plans" / "odd.toml").write_text(text)
    with pytest.raises(ValueError, match=reason):
        load_map("odd")


def test_a_wrong_suite_says_what_is_wrong(shelf: Path) -> None:
    (shelf / "suites" / "odd.toml").write_text('split = "holiday"\nmaps = ["demo"]\nepisode = 4\n')
    with pytest.raises(ValueError, match=r"(?s)split.*fingerprints.*episode\b.*Extra inputs"):
        load_suite("odd")
    (shelf / "suites" / "odd.toml").write_bytes(b'split = "caf\xe9"')  # not UTF-8
    with pytest.raises(ValueError, match=r"^suites/odd\.toml: .*0xe9"):
        load_suite("odd")


def test_a_suite_opens_once_through_all_the_maps_and_then_again(maps: list[WarehouseMap]) -> None:
    whole = open_suite(suite_of(maps), Reference)
    assert whole.batch == Batch(envs=12, first_env=100, seed=5, demand_seed=6, threads=1)
    assert whole.rules == suite_of(maps).rules
    assert [floor.name for floor in whole.maps] == ["plan-1", "plan-2", "plan-3"]


@pytest.mark.parametrize(("first", "count", "envs"), [(0, 5, 5), (5, None, 7), (5, 3, 3), (11, 1, 1), (11, None, 1)])
def test_a_suite_opens_in_parts(maps: list[WarehouseMap], first: int, count: int | None, envs: int) -> None:
    part = open_suite(suite_of(maps), Reference, first=first, count=count, threads=2)
    assert part.batch == Batch(envs=envs, first_env=100 + first, seed=5, demand_seed=6, threads=2)
    assert len(part.maps) == 3  # each warehouse keeps the map that it has in the whole suite


@pytest.mark.parametrize(("first", "count"), [(-1, None), (12, None), (0, 0), (0, 13), (5, 8), (3, -1)])
def test_there_is_nothing_outside_a_suite(maps: list[WarehouseMap], first: int, count: int | None) -> None:
    with pytest.raises(ValueError, match="12 scenarios"):
        open_suite(suite_of(maps), Reference, first=first, count=count)


def test_a_test_suite_is_opened_on_purpose(maps: list[WarehouseMap]) -> None:
    suite = suite_of(maps, split="test")
    with pytest.raises(ValueError, match="final"):
        open_suite(suite, Reference)
    assert open_suite(suite, Reference, final=True).batch.envs == 12


def test_a_map_that_has_changed_is_not_played(maps: list[WarehouseMap], shelf: Path) -> None:
    (shelf / "plans" / "plan-2.toml").write_text('rows = ["XX...G"]\n')
    with pytest.raises(ValueError, match="plan-2"):
        open_suite(suite_of(maps), Reference)
