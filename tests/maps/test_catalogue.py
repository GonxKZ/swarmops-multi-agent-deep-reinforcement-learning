"""Plans and suites as the package brings them, and which part of a suite opens each call."""

from importlib.resources import files
from pathlib import Path

import pytest

from swarmops.contracts.evaluation import Suite
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Batch, Rules
from swarmops.maps import catalogue
from swarmops.maps.catalogue import load_map, load_suite, open_suite
from swarmops.simulators.reference import Reference

PACKAGE = Path(str(files("swarmops.maps")))


@pytest.fixture
def shelf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty catalogue."""
    for name in ("plans", "suites"):
        (tmp_path / name).mkdir()
    monkeypatch.setattr(catalogue, "_FOLDER", tmp_path)
    return tmp_path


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


@pytest.mark.parametrize("path", sorted(PACKAGE.glob("plans/*")), ids=lambda path: path.name)
def test_every_plan_of_the_package_is_a_warehouse(path: Path) -> None:
    assert path.suffix == ".toml"
    assert load_map(path.stem).name == path.stem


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
        ("rows = [", "odd.toml"),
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
