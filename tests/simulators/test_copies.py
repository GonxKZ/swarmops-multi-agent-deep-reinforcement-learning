"""A copy can come from a file that somebody has changed: whatever it says, it has to be a state that can happen."""

from collections.abc import Callable
from typing import Any

import pytest
from staging import rearrange

from swarmops.contracts.config import Component
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Batch, Energy, Rules, Simulator, StepArrays
from swarmops.simulators import SIMULATORS

type Change = Callable[[dict[str, Any]], object]


def warehouse(name: str = "reference") -> Simulator:
    """Shelves 0, 1 and 2 at rest, two robots with energy, and two orders open."""
    rules = Rules(robots=2, open_orders=2, energy=Energy(capacity=10), lift_steps=3, episode_steps=20)
    floor = WarehouseMap.from_rows("small", ["XXXX.", ".#..G"])
    simulator = SIMULATORS.build(Component(name=name))(rules, Batch(), [floor])
    simulator.reset(StepArrays())
    return simulator


def robot(number: int = 0, **values: object) -> Change:
    return lambda state: state["robots"][number].update(values)


CHANGES: dict[str, tuple[Change, str]] = {
    "a robot less": (lambda state: state["robots"].pop(), "not as many"),
    "a shelf less": (lambda state: state["shelves"].pop(), "not as many"),
    "a robot in a wall": (robot(cell=[1, 1]), "a robot is where it cannot be"),
    "a robot out of the map": (robot(cell=[-1, 0]), "a robot is where it cannot be"),
    "more energy than fits": (robot(energy=11), "too much energy"),
    "energy below zero": (robot(energy=-1), "too much energy, or too little"),
    "busy for ever": (robot(busy=3), "busy for too long"),
    "a counter less": (lambda state: state["robots"][0]["totals"].pop(), "totals"),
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
    "a delivery that nobody made": (lambda state: state.update(delivered=1), "the orders do not add up"),
    "text for a number": (robot(energy="much"), "not the copy of a warehouse"),
    "a number of a hundred digits": (lambda state: state.update(drawn=10**100), "not the copy of a warehouse"),
    "a heading that does not exist": (robot(heading=4), "not the copy of a warehouse"),
    "something missing": (lambda state: state.pop("clock"), "not the copy of a warehouse"),
}


@pytest.mark.parametrize("case", CHANGES)
def test_a_state_that_cannot_happen_is_refused(case: str) -> None:
    simulator, (change, reason) = warehouse(), CHANGES[case]
    before = simulator.digest(0)
    with pytest.raises(ValueError, match=reason):
        rearrange(simulator, 0, change)
    assert simulator.digest(0) == before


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
