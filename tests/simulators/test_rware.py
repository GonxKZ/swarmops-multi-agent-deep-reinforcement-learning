"""Whole episodes side by side with RWARE 2.0.0. In every step: places, shelves, requests, rewards and vectors."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray
from published import HEADINGS, warehouse_of
from recording import Restless

from swarmops import _core
from swarmops.contracts.config import Component
from swarmops.contracts.control import Controller, Dispatcher, Goals
from swarmops.contracts.grid import Event, Use
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Batch, Rules, Simulator, StepArrays, Tie
from swarmops.dispatchers import DISPATCHERS
from swarmops.simulators import SIMULATORS

SOLID = [name for name in SIMULATORS.names() if name != "ghost"]


class SameRequests:
    """Takes the place of the generator of RWARE, and asks for the shelves of our own sequence."""

    def __init__(self, seed: int, env: int, shelves: list[Any]) -> None:
        zero = np.zeros(1, np.uint64)
        bits = _core.draw(seed, np.array([env], np.uint64), zero, zero, Use.REQUEST, 10_000)[0].tolist()
        self._sequence = iter([shelves[draw * len(shelves) >> 64] for draw in bits])

    def choice(self, candidates: list[Any]) -> object:
        return next(shelf for shelf in self._sequence if shelf in candidates)


def side_by_side(name: str, floor: WarehouseMap, rules: Rules, batch: Batch) -> tuple[Any, Simulator]:
    """RWARE starts where our episode does, and from there each one goes its own way."""
    ours = SIMULATORS.build(Component(name=name))(rules, batch, [floor])
    ours.reset(StepArrays())
    theirs = warehouse_of(floor, rules)
    cells, headings = ours.state.cells[0].tolist(), ours.state.headings[0].tolist()
    for agent, cell, heading in zip(theirs.agents, cells, headings, strict=True):
        agent.y, agent.x = ours.layout.position(cell)
        agent.dir = HEADINGS[heading]
    theirs._recalc_grid()  # noqa: SLF001 - there is no other way to put its robots somewhere
    theirs._np_random = SameRequests(batch.demand_seed, batch.first_env, theirs.shelfs)  # noqa: SLF001
    asked = list[Any]()
    for _ in range(rules.open_orders):
        asked.append(theirs.np_random.choice([shelf for shelf in theirs.shelfs if shelf not in asked]))
    theirs.request_queue = asked
    return theirs, ours


def compare(theirs: Any, ours: Simulator, choose: Callable[[StepArrays], NDArray[np.uint8]]) -> int:
    """Play the episode in both and return how many orders were delivered in it."""
    out, state = StepArrays.allocate(1, ours.rules.robots, ours.rules.sensor_range, rware=True), ours.state
    assert out.events is not None
    assert out.reward is not None
    assert out.truncated is not None
    assert out.rware is not None
    delivered = 0
    for t in range(ours.rules.episode_steps):
        actions, before = choose(out), [(agent.y, agent.x) for agent in theirs.agents]
        vectors, rewards, done, _, _ = theirs.step(actions.tolist())
        now = [(agent.y, agent.x) for agent in theirs.agents]
        # RWARE breaks its ties by the order of a Python set, so here whoever moved there goes first. Nothing else is
        # told: all the rest has to come out by itself.
        ours.set_priority(np.array([[int(new == old) for new, old in zip(now, before, strict=True)]], np.uint32))
        ours.step(actions[None], out)
        assert [ours.layout.position(cell) for cell in state.cells[0].tolist()] == now, t
        assert [HEADINGS[heading] for heading in state.headings[0].tolist()] == [a.dir for a in theirs.agents], t
        shelves = [ours.layout.position(cell) for cell in state.shelf_cells[0].tolist()]
        assert shelves == [(shelf.y, shelf.x) for shelf in theirs.shelfs], t
        asked = {theirs.shelfs.index(shelf) for shelf in theirs.request_queue}
        assert set(ours.orders(0)[:, 0].tolist()) == asked, t
        assert out.reward[0].tolist() == rewards, t
        assert out.truncated[0] == done
        np.testing.assert_array_equal(out.rware[0], np.stack(vectors), err_msg=str(t))
        delivered += int((out.events[0] & Event.DELIVERED != 0).sum())
    return delivered


crowds = st.builds(
    Rules,
    robots=st.integers(2, 18),
    open_orders=st.integers(1, 5),
    reissue_lifted=st.just(value=True),
    episode_steps=st.just(60),
    sensor_range=st.integers(1, 2),
    tie=st.just(Tie.GIVEN),
)


@pytest.mark.parametrize("name", SOLID)
@settings(deadline=None, max_examples=40, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(rules=crowds, seed=st.integers(0, 2**32))
def test_a_crowded_warehouse(name: str, drawn_maps: dict[str, WarehouseMap], rules: Rules, seed: int) -> None:
    """Up to 18 robots in 25 cells that move at random, with the stations next to the shelves so that some deliver."""
    batch = Batch(first_env=seed % 1000, seed=seed, demand_seed=seed)
    theirs, ours = side_by_side(name, drawn_maps["crowded"], rules, batch)
    noise = np.random.default_rng(seed)
    compare(
        theirs, ours, lambda _: noise.choice(5, p=[0.02, 0.6, 0.12, 0.12, 0.14], size=rules.robots).astype(np.uint8)
    )


@pytest.mark.slow
@pytest.mark.parametrize("name", SOLID)
def test_robots_that_work(name: str, rware_maps: dict[str, WarehouseMap]) -> None:
    """On its own maps and for whole episodes, with somebody who knows where to go."""
    delivered = 0
    for size, robots in (("tiny", 2), ("tiny", 4), ("small", 4), ("medium", 8)):
        rules = Rules(robots=robots, open_orders=robots, reissue_lifted=True, tie=Tie.GIVEN)
        theirs, ours = side_by_side(name, rware_maps[size], rules, Batch(first_env=7, seed=11, demand_seed=13))
        dispatcher, controller = DISPATCHERS.build(Component(name="nearest")), Restless()
        dispatcher.reset(ours)
        controller.reset(ours)
        delivered += compare(theirs, ours, errands(ours, dispatcher, controller))
    assert delivered >= 50  # robots that wander do not deliver, and nothing would be known about orders and rewards


def errands(
    simulator: Simulator, dispatcher: Dispatcher, controller: Controller
) -> Callable[[StepArrays], NDArray[np.uint8]]:
    goals = Goals.allocate(1, simulator.rules.robots)

    def choose(out: StepArrays) -> NDArray[np.uint8]:
        dispatcher.assign(simulator, goals)
        actions = np.zeros((1, simulator.rules.robots), np.uint8)
        controller.act(simulator, out, goals, actions)
        return actions[0]

    return choose
