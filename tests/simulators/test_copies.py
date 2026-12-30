"""A copy can come from a file that somebody has changed: whatever it says, its accounts have to add up."""

from collections.abc import Callable
from contextlib import suppress
from typing import Any

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from pydantic import JsonValue
from staging import rearrange
from strategies import Game, games

from swarmops.contracts.config import Component
from swarmops.contracts.grid import Counter
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Batch, Energy, Rules, Simulator, StepArrays
from swarmops.simulators import SIMULATORS

type Change = Callable[[dict[str, Any]], object]


def warehouse(name: str = "reference", arrivals: float | None = None) -> Simulator:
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
    """Those of the first robot and those of the warehouse, with draws for as many orders as they say."""

    def change(state: dict[str, Any]) -> None:
        for column, total in totals.items():
            state["robots"][0]["totals"][column] = total
        state |= {"drawn": 99} | values

    return change


CHANGES: dict[str, tuple[Change, str]] = {
    "a robot less": (lambda state: state["robots"].pop(), "not as many"),
    "a shelf less": (lambda state: state["shelves"].pop(), "not as many"),
    "a robot in a wall": (robot(cell=[1, 1]), "a robot is where it cannot be"),
    "a robot out of the map": (robot(cell=[-1, 0]), "a robot is where it cannot be"),
    "more energy than fits": (robot(energy=11), "too much energy"),
    "energy below zero": (robot(energy=-1), "too much energy, or too little"),
    "busy for ever": (robot(busy=3), "busy for too long"),
    "a counter less": (lambda state: state["robots"][0]["totals"].pop(), "totals"),
    "a counter more": (lambda state: state["robots"][0]["totals"].append(0), "totals"),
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
    "an order that nobody drew": (lambda state: state.update(drawn=1), "the orders are not those of its loop"),
    "text for a number": (robot(energy="much"), "not the copy of a warehouse"),
    "a number of a hundred digits": (lambda state: state.update(drawn=10**100), "not the copy of a warehouse"),
    "a heading that does not exist": (robot(heading=4), "not the copy of a warehouse"),
    "something missing": (lambda state: state.pop("clock"), "not the copy of a warehouse"),
    "events, which no copy holds": (robot(events=-1), "not the copy of a warehouse"),
    "a wait, which no copy holds": (robot(wait=-5), "not the copy of a warehouse"),
}


@pytest.mark.parametrize("case", CHANGES)
def test_a_state_that_does_not_add_up_is_refused(case: str) -> None:
    simulator, (change, reason) = warehouse(), CHANGES[case]
    before = simulator.digest(0)
    with pytest.raises(ValueError, match=reason):
        rearrange(simulator, 0, change)
    assert simulator.digest(0) == before


@pytest.mark.parametrize(
    "changes",
    [
        {"drawn": 1},
        {"rejected": 2**32 - 1, "created": 2**32 - 1},
        {"orders": [[1, 1], [1], [], []], "created": 3},
    ],
)
def test_an_open_loop_has_its_own_accounts(changes: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="the orders are not those of its loop"):
        rearrange(warehouse(arrivals=0.0), 0, lambda state: state.update(changes))


def places(value: JsonValue, path: tuple[str | int, ...] = ()) -> list[tuple[str | int, ...]]:
    """Where each number of a state is."""
    if not isinstance(value, dict | list):
        return [path]
    inside = value.items() if isinstance(value, dict) else enumerate(value)
    return [place for key, some in inside for place in places(some, (*path, key))]


@settings(deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(game=games(), name=st.sampled_from(["reference", "ghost"]), data=st.data())
def test_whatever_is_accepted_can_be_played_to_the_end(game: Game, name: str, data: st.DataObject) -> None:
    simulator = SIMULATORS.build(Component(name=name))(game.rules, game.batch, game.maps)
    simulator.reset(StepArrays())
    cut = data.draw(st.integers(0, len(game.actions) - 1))
    for actions in game.actions[:cut]:
        simulator.step(actions, StepArrays())

    def spoil(state: dict[str, Any]) -> None:
        for path in data.draw(st.lists(st.sampled_from(places(state)), min_size=1, max_size=2)):
            inside: Any = state
            for key in path[:-1]:
                inside = inside[key]
            inside[path[-1]] = data.draw(st.sampled_from([-1, 0, 1, 2, 5, 2**16, 2**32 - 1]))

    with suppress(ValueError):
        rearrange(simulator, 0, spoil)
    for actions in game.actions[simulator.state.step[0] :]:
        simulator.step(actions, StepArrays())


def test_only_ghosts_can_be_in_the_same_place() -> None:
    def together(state: dict[str, Any]) -> None:
        for one in state["robots"]:
            one.update(cell=[1, 0])

    def over_another_shelf(state: dict[str, Any]) -> None:
        state["robots"][0].update(cell=[0, 0], load=1)
        state["robots"][1].update(cell=[1, 0])
        state["shelves"][1] = [0, 0]

    for change in (together, over_another_shelf):
        rearrange(warehouse("ghost"), 0, change)
        with pytest.raises(ValueError, match="where it cannot"):
            rearrange(warehouse(), 0, change)
