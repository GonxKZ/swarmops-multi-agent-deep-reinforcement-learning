"""A copy can come from a file that somebody has changed: whatever it says, its accounts have to add up."""

from contextlib import suppress
from typing import Any

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from pydantic import JsonValue
from simulators.situations import REARRANGE, Change
from strategies import Game, games

from swarmops.contracts.config import Component
from swarmops.contracts.grid import Counter
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Batch, Energy, Rules, Simulator, StepArrays
from swarmops.simulators import SIMULATORS

SOLID = [name for name in SIMULATORS.names() if name != "ghost"]
every_simulator = pytest.mark.parametrize("name", SOLID)


def warehouse(name: str, arrivals: float | None = None) -> Simulator:
    """Four shelves at rest, two robots with energy that have waited three steps, and in a closed loop two orders."""
    rules = Rules(
        robots=2, open_orders=2, arrivals_per_step=arrivals, energy=Energy(capacity=10), lift_steps=3, episode_steps=20
    )
    floor = WarehouseMap.from_rows("small", ["XXXX.", ".#..G"])
    simulator = SIMULATORS.build(Component(name=name))(rules, Batch(), [floor])
    simulator.reset(StepArrays())
    for _ in range(3):
        simulator.step(np.zeros((1, 2), np.uint8), StepArrays())
    return simulator


def robot(number: int = 0, **values: object) -> Change:
    return lambda state: state["robots"][number].update(values)


def accounts(totals: dict[Counter, int], **values: int) -> Change:
    """Those of the first robot and those of the warehouse."""

    def change(state: dict[str, Any]) -> None:
        for column, total in totals.items():
            state["robots"][0]["totals"][column] = total
        state |= values

    return change


CHANGES: dict[str, tuple[Change, str]] = {
    "a robot less": (lambda state: state["robots"].pop(), "not as many"),
    "a shelf less": (lambda state: state["shelves"].pop(), "not as many"),
    "a robot in a wall": (robot(cell=[1, 1]), "a robot is where it cannot be"),
    "a robot out of the map": (robot(cell=[-1, 0]), "a robot is where it cannot be"),
    "more energy than fits": (robot(energy=11), "too much energy"),
    "energy below zero": (robot(energy=-1), "too much energy, or too little"),
    "busy for ever": (robot(busy=3), "busy for too long"),
    "a step that counts nowhere": (lambda state: state.update(clock=4), "the totals of a robot do not add up"),
    "more steps than the clock says": (accounts({Counter.TURNED: 2**32 - 1}), "the totals of a robot do not add up"),
    "more deliveries than steps": (
        accounts({Counter.DELIVERED: 4}, delivered=4, created=6),
        "the totals of a robot do not add up",
    ),
    "energy that nobody has spent": (robot(energy=9), "the totals of a robot do not add up"),
    "more charge than a charger gives": (
        accounts({Counter.ENERGY_SPENT: 61, Counter.ENERGY_CHARGED: 61}),
        "the totals of a robot do not add up",
    ),
    "a load that is somewhere else": (robot(cell=[1, 0], load=1), "a shelf is not with its robot"),
    "a load that does not exist": (robot(load=9), "a shelf is not with its robot"),
    "a load below zero": (robot(load=-1), "a shelf is not with its robot"),
    "a shelf in the aisle": (lambda state: state["shelves"].__setitem__(0, [1, 0]), "a shelf rests where it cannot"),
    "two shelves in one place": (
        lambda state: state["shelves"].__setitem__(0, [0, 1]),
        "a shelf rests where it cannot",
    ),
    "a clock that has not come": (lambda state: state.update(clock=21), "the clock is wrong"),
    "an order less": (lambda state: state.update(orders=[[0], [], [], []]), "the orders do not add up"),
    "orders from tomorrow": (lambda state: state.update(orders=[[5], [5], [], []]), "the orders do not add up"),
    "a delivery out of the accounts": (lambda state: state.update(delivered=1), "the orders do not add up"),
    "a delivery that no robot made": (accounts({}, delivered=1, created=3), "the orders do not add up"),
    "two orders for one shelf": (
        lambda state: state.update(orders=[[0, 0], [], [], []]),
        "the orders are not those of its loop",
    ),
    "an order rejected in a closed loop": (accounts({}, rejected=1, created=3), "the orders are not those of its loop"),
}

# What can only be said in the text of the reference.
MISTYPED: dict[str, tuple[Change, str]] = {
    "a counter less": (lambda state: state["robots"][0]["totals"].pop(), "totals"),
    "a counter more": (lambda state: state["robots"][0]["totals"].append(0), "totals"),
    "text for a number": (robot(energy="much"), "not the copy of a warehouse"),
    "a number of a hundred digits": (lambda state: state.update(drawn=10**100), "not the copy of a warehouse"),
    "a heading that does not exist": (robot(heading=4), "not the copy of a warehouse"),
    "something missing": (lambda state: state.pop("clock"), "not the copy of a warehouse"),
    "events, which no copy holds": (robot(events=-1), "not the copy of a warehouse"),
    "a wait, which no copy holds": (robot(wait=-5), "not the copy of a warehouse"),
}


def assert_refused(name: str, simulator: Simulator, change: Change, reason: str) -> None:
    before = simulator.digest(0)
    with pytest.raises(ValueError, match=reason):
        REARRANGE[name](simulator, 0, change)
    assert simulator.digest(0) == before


@every_simulator
@pytest.mark.parametrize("case", CHANGES)
def test_a_state_that_does_not_add_up_is_refused(name: str, case: str) -> None:
    assert_refused(name, warehouse(name), *CHANGES[case])


@pytest.mark.parametrize("case", MISTYPED)
def test_a_text_that_is_not_a_state_is_refused(case: str) -> None:
    assert_refused("reference", warehouse("reference"), *MISTYPED[case])


def test_a_heading_that_does_not_exist_is_refused() -> None:
    assert_refused("native", warehouse("native"), robot(heading=4), "a robot looks nowhere")


@every_simulator
@pytest.mark.parametrize(
    "changes",
    [
        {"drawn": 1},
        {"rejected": 2**32 - 1, "created": 2**32 - 1},
        {"orders": [[1, 1], [1], [], []], "created": 3},
    ],
)
def test_an_open_loop_has_its_own_accounts(name: str, changes: dict[str, Any]) -> None:
    reason = "the orders are not those of its loop"
    assert_refused(name, warehouse(name, arrivals=0.0), lambda state: state.update(changes), reason)


@every_simulator
def test_the_orders_of_a_shelf_go_from_the_oldest_to_the_newest(name: str) -> None:
    simulator = warehouse(name, arrivals=0.0)
    REARRANGE[name](simulator, 0, lambda state: state.update(orders=[[1, 2], [], [], []], created=2))
    assert simulator.orders(0).tolist() == [[0, 1], [0, 2]]
    assert_refused(name, simulator, lambda state: state.update(orders=[[2, 1], [], [], []]), "the orders do not add up")


@every_simulator
def test_after_the_last_place_of_the_sequence_comes_the_first(name: str) -> None:
    """Of the requests, which are numbered with 32 bits. Whoever has gone round has used fewer places than orders."""
    floor, rules = WarehouseMap.from_rows("row", ["XXXG"]), Rules(robots=1, open_orders=1, episode_steps=9)
    simulator = SIMULATORS.build(Component(name=name))(rules, Batch(), [floor])
    simulator.reset(StepArrays())

    def about_to_deliver(state: dict[str, Any]) -> None:
        [asked] = [shelf for shelf, orders in enumerate(state["orders"]) if orders]
        state["robots"][0].update(cell=[0, 3], load=asked)
        state["shelves"][asked] = [0, 3]
        state["drawn"] = 2**32 - 1

    REARRANGE[name](simulator, 0, about_to_deliver)
    simulator.step(np.zeros((1, 1), np.uint8), StepArrays())
    assert simulator.state.counters[0, 0, Counter.DELIVERED] == 1
    seen = dict[str, Any]()
    REARRANGE[name](simulator, 0, seen.update)  # and it takes back the copy that it has just made
    assert seen["drawn"] < seen["created"] == 2


def places(value: JsonValue, path: tuple[str | int, ...] = ()) -> list[tuple[str | int, ...]]:
    """Where each number of a state is."""
    if not isinstance(value, dict | list):
        return [path]
    inside = value.items() if isinstance(value, dict) else enumerate(value)
    return [place for key, some in inside for place in places(some, (*path, key))]


def spoiled(data: st.DataObject, state: dict[str, Any]) -> Change:
    """One or two numbers that somebody has changed."""
    paths = data.draw(st.lists(st.sampled_from(places(state)), min_size=1, max_size=2))
    values = [data.draw(st.sampled_from([0, 1, 2, 5, 2**16, 2**32 - 1])) for _ in paths]

    def change(state: dict[str, Any]) -> None:
        for path, value in zip(paths, values, strict=True):
            inside: Any = state
            for key in path[:-1]:
                inside = inside[key]
            inside[path[-1]] = value

    return change


@settings(deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(game=games(), data=st.data())
def test_everybody_takes_the_same_copies_and_can_play_them_to_the_end(game: Game, data: st.DataObject) -> None:
    simulators = {name: SIMULATORS.build(Component(name=name))(game.rules, game.batch, game.maps) for name in REARRANGE}
    cut = data.draw(st.integers(0, len(game.actions) - 1))
    states = {name: dict[str, Any]() for name in simulators}
    for name, simulator in simulators.items():
        simulator.reset(StepArrays())
        for actions in game.actions[:cut]:
            simulator.step(actions, StepArrays())
        REARRANGE[name](simulator, 0, states[name].update)
    assert states["native"] == states["reference"]

    change, taken = spoiled(data, states["reference"]), set[str]()
    for name, simulator in simulators.items():
        with suppress(ValueError):
            REARRANGE[name](simulator, 0, change)
            taken.add(name)
        for actions in game.actions[simulator.state.step[0] :]:
            simulator.step(actions, StepArrays())
    assert ("native" in taken) == ("reference" in taken)
    assert simulators["native"].digest(0) == simulators["reference"].digest(0)


def test_only_ghosts_can_be_in_the_same_place() -> None:
    def together(state: dict[str, Any]) -> None:
        for one in state["robots"]:
            one.update(cell=[1, 0])

    def over_another_shelf(state: dict[str, Any]) -> None:
        state["robots"][0].update(cell=[0, 0], load=1)
        state["robots"][1].update(cell=[1, 0])
        state["shelves"][1] = [0, 0]

    for change in (together, over_another_shelf):
        REARRANGE["ghost"](warehouse("ghost"), 0, change)
        for name in SOLID:
            assert_refused(name, warehouse(name), change, "where it cannot")
