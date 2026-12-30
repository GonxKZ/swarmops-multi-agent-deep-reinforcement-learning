"""What the contracts promise by themselves, before any implementation."""

import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError
from strategies import floors

from swarmops.contracts.config import Strict
from swarmops.contracts.evaluation import Suite
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Energy, Layout, Rules

SMALLEST = Rules(robots=1, open_orders=1)


@given(floors())
def test_a_map_is_its_drawing(floor: WarehouseMap) -> None:
    again = WarehouseMap.from_rows("another name", floor.rows, seconds_per_step=1.0)
    np.testing.assert_array_equal(again.flags, floor.flags)
    assert again.fingerprint == floor.fingerprint
    turned = WarehouseMap("turned", np.rot90(floor.flags))
    assert turned.flags.flags.c_contiguous  # the native code takes no other layout
    assert turned.rows == tuple("".join(column) for column in zip(*floor.rows, strict=True))[::-1]


def test_a_map_does_not_change_with_the_array_it_came_from() -> None:
    marks = np.array([[2, 0, 4]], np.uint8)
    floor = WarehouseMap("mine", marks)
    marks[0, 1] = 1  # the array still belongs to the caller
    assert floor.rows == ("X.G",)
    with pytest.raises(ValueError, match="read-only"):
        floor.flags[0, 1] = 1


@pytest.mark.parametrize("rows", [[], [""], ["X.G", "X"], ["X?G"], ["X.."], ["..G"]])
def test_what_is_not_a_warehouse_is_not_a_map(rows: list[str]) -> None:
    with pytest.raises(ValueError, match="map 'bad'"):
        WarehouseMap.from_rows("bad", rows)


@pytest.mark.parametrize("seconds", [0.0, -5.0, math.nan, math.inf, -math.inf, 5e-324, 1e308])
def test_a_step_lasts_something_that_orders_per_hour_can_be_divided_by(seconds: float) -> None:
    with pytest.raises(ValueError, match="map 'bad': seconds_per_step"):
        WarehouseMap.from_rows("bad", ["X.G"], seconds)


def test_aisle_cells_are_those_where_a_loaded_robot_can_always_stand() -> None:
    assert WarehouseMap.from_rows("small", ["X.G", "#C."]).aisle_cells == 4


@given(st.integers(1, 9), st.integers(1, 9), st.integers(1, 3), st.data())
def test_a_cell_has_one_position(height: int, width: int, border: int, data: st.DataObject) -> None:
    layout = Layout(height, width, border)
    row, column = data.draw(st.tuples(st.integers(0, height - 1), st.integers(0, width - 1)))
    assert layout.position(layout.cell(row, column)) == (row, column)


@pytest.mark.parametrize(
    "wrong",
    [
        {"robots": 0},
        {"robots": 256},  # each one shows its neighbours a number from 1 to 255
        {"open_orders": 0},
        {"open_orders": 65_536},  # there cannot be so many shelves, and an engine may keep a place for each order
        {"arrivals_per_step": math.inf},
        {"arrivals_per_step": math.nan},
        {"arrivals_per_step": 1e9},
        {"fault_probability": 1.0},
        {"fault_probability": math.nan},
        {"sensor_dropout": 1.0},
        {"episode_steps": 2**32},
        {"lift_steps": 0},
        {"service_steps": 65_536},  # `busy` has 16 bits
        {"fault_steps": 65_536},
        {"energy": {"capacity": 2**31}},  # `energy` has 32, with sign
        {"energy": {"move": -1}},
        {"followin": True},
    ],
    ids=str,
)
def test_rules_that_no_simulator_could_play_are_rejected(wrong: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Rules.model_validate(SMALLEST.model_dump() | wrong)


def largest(model: type[Strict], field: str, others: dict[str, object]) -> int:
    """The largest value that a field takes, found by trying."""
    low, high = 0, 2**40
    while low < high:
        middle = (low + high + 1) // 2
        try:
            model.model_validate(others | {field: middle})
            low = middle
        except ValidationError:
            high = middle - 1
    return low


def test_the_totals_of_the_longest_and_dearest_episode_fit_in_their_arrays() -> None:
    longest = largest(Rules, "episode_steps", {"robots": 1, "open_orders": 1})
    costs = {name: largest(Energy, name, {}) for name in Energy.model_fields}
    capacity = costs.pop("capacity")
    assert max(costs.values()) * longest < 2**32  # StateView.counters
    assert capacity + costs["charge"] < 2**31  # StateView.energy


def test_a_fingerprint_counts_the_defaults() -> None:
    assert SMALLEST.fingerprint() == Rules(robots=1, open_orders=1, episode_steps=500).fingerprint()
    assert SMALLEST.fingerprint() != Rules(robots=1, open_orders=1, episode_steps=499).fingerprint()


def test_a_suite_has_one_fingerprint_per_map() -> None:
    suite = {"name": "s", "split": "demo", "rules": SMALLEST, "episodes_per_map": 1, "first_env": 0}
    Suite.model_validate(suite | {"maps": ("a", "b"), "fingerprints": ("1", "2")})
    for wrong in ({"maps": ("a", "b"), "fingerprints": ("1",)}, {"maps": (), "fingerprints": ()}):
        with pytest.raises(ValidationError):
            Suite.model_validate(suite | wrong)
    with pytest.raises(ValidationError):
        Suite.model_validate(suite | {"maps": ("a",), "fingerprints": ("1",), "first_env": -1})
