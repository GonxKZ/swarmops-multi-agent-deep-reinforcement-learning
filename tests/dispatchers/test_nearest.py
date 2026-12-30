"""Whom `nearest` sends where, on drawings small enough to count the steps."""

from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from staging import rearrange

from swarmops import _core
from swarmops.contracts.config import Component
from swarmops.contracts.control import Goals
from swarmops.contracts.grid import NONE, Counter, Heading, Task
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Batch, Rules, Simulator, StepArrays
from swarmops.controllers import CONTROLLERS
from swarmops.dispatchers import DISPATCHERS
from swarmops.simulators import SIMULATORS


def stage(
    rows: list[str], robots: list[dict[str, Any]], orders: list[list[int]], *, seed: int = 0, **options: Any
) -> Simulator:
    """A warehouse with its robots and its orders where the test says, after nine steps of waiting."""
    rules = Rules(robots=len(robots), open_orders=20, arrivals_per_step=0.0, **options)
    floor = WarehouseMap.from_rows("drawing", rows)
    simulator = SIMULATORS.build(Component(name="reference"))(rules, Batch(seed=seed), [floor])
    simulator.reset(StepArrays())

    def put(state: dict[str, Any]) -> None:
        state |= {"clock": 9, "orders": orders, "created": sum(map(len, orders))}
        for number, changes in enumerate(robots):
            state["robots"][number] |= {"heading": Heading.EAST} | changes
            state["robots"][number]["totals"][Counter.WAITED] = 9
            if (load := changes.get("load")) is not None:
                state["shelves"][load] = changes["cell"]

    rearrange(simulator, 0, put)
    return simulator


def goals_of(simulator: Simulator) -> list[tuple[int, tuple[int, int] | None, int, int]]:
    dispatcher = DISPATCHERS.build(Component(name="nearest"))
    dispatcher.reset(simulator)
    goals = Goals.allocate(1, simulator.rules.robots)
    dispatcher.assign(simulator, goals)
    cells = [None if cell == NONE else simulator.layout.position(cell) for cell in goals.cell[0].tolist()]
    rows = zip(goals.task[0].tolist(), cells, goals.shelf[0].tolist(), goals.remaining[0].tolist(), strict=True)
    return list(rows)


def test_an_empty_robot_goes_for_the_nearest_order() -> None:
    """The second shelf is one step away, then lifting takes two and the station is five steps further."""
    simulator = stage(["X.X....G"], [{"cell": (0, 1)}], [[0], [5]], lift_steps=2)
    assert goals_of(simulator) == [(Task.FETCH, (0, 2), 1, 1 + 2 + 5)]


def test_nobody_goes_for_what_cannot_be_delivered() -> None:
    """With its load, a robot does not get past the third shelf, which stands between the other two and the station."""
    rows, robots = ["X.X.X..G"], [{"cell": (0, 1)}]
    assert goals_of(stage(rows, robots, [[0], [5], []])) == [(Task.IDLE, None, NONE, 0)]
    assert goals_of(stage(rows, robots, [[0], [5], [7]])) == [(Task.FETCH, (0, 4), 2, 3 + 1 + 3)]


def test_turning_counts() -> None:
    """The shelf behind it is as near as the other one, but it would have to turn twice."""
    simulator = stage(["X.X", "...", "G.."], [{"cell": (0, 1)}], [[0], [5]])
    assert [(task, cell) for task, cell, _, _ in goals_of(simulator)] == [(Task.FETCH, (0, 2))]


def test_of_two_orders_as_near_it_takes_the_oldest() -> None:
    for orders, chosen in (([[3], [2]], 1), ([[2], [3]], 0), ([[2], [2]], 0)):
        simulator = stage([".X.", "...", ".X.", "G.."], [{"cell": (1, 1)}], orders)
        assert [shelf for _, _, shelf, _ in goals_of(simulator)] == [chosen]


def test_a_loaded_robot_delivers_and_then_puts_the_shelf_down() -> None:
    robot = {"cell": (0, 2), "load": 0}
    assert goals_of(stage(["X...G"], [robot], [[4]])) == [(Task.DELIVER, (0, 4), 0, 2)]
    assert goals_of(stage(["X...G"], [robot], [[]], lift_steps=3)) == [(Task.STOW, (0, 0), 0, 2 + 2 + 3)]


def test_a_shelf_can_go_to_any_free_place() -> None:
    """The place of the first shelf is nearer than that of the second one, which is the one that it carries."""
    robots = [{"cell": (0, 2), "load": 1, "heading": Heading.WEST}, {"cell": (1, 6), "load": 0}]
    simulator = stage(["X.....X", "......G"], robots, [[4], []])
    assert goals_of(simulator) == [(Task.STOW, (0, 0), 1, 2 + 1), (Task.DELIVER, (1, 6), 0, 0)]


def test_a_robot_without_a_place_takes_none_from_the_others() -> None:
    """The one on the right cannot leave its shelf anywhere, whoever chooses first."""
    robots = [{"cell": (0, 3), "load": 2}, {"cell": (0, 0), "load": 0}]
    for seed in range(8):
        simulator = stage(["XX#.X", "..#.G"], robots, [[], [], []], seed=seed)
        rearrange(simulator, 0, lambda state: state["shelves"].__setitem__(1, (0, 4)))
        assert goals_of(simulator) == [(Task.IDLE, None, NONE, 0), (Task.STOW, (0, 0), 0, 1)]


def test_nobody_takes_what_another_one_has() -> None:
    """Three robots and two orders: two of them go, each for its own, and nobody goes for a shelf in the air."""
    robots: list[dict[str, Any]] = [{"cell": (0, 1)}, {"cell": (1, 1)}, {"cell": (1, 2)}]
    simulator = stage(["X.X", "...", "G.G"], robots, [[1], [2]])
    chosen = goals_of(simulator)
    assert sorted(shelf for _, _, shelf, _ in chosen) == [0, 1, NONE]
    robots[2]["load"] = 1
    chosen = goals_of(stage(["X.X", "...", "G.G"], robots, [[1], [2]]))
    assert chosen[2][:3] == (Task.DELIVER, (2, 2), 1)
    assert sorted(shelf for _, _, shelf, _ in chosen[:2]) == [0, NONE]


def test_the_turn_changes_with_the_episode() -> None:
    first = set[tuple[bool, ...]]()
    simulator = stage(["X..", "G.."], [{"cell": (0, 1)}, {"cell": (0, 2)}], [[0]])
    for episode in range(20):
        simulator.restart(0, episode)
        rearrange(simulator, 0, lambda state: state.update(orders=[[0]], created=1))
        first.add(tuple(task == Task.FETCH for task, *_ in goals_of(simulator)))
    assert first == {(True, False), (False, True)}


def test_the_turn_lasts_the_whole_episode() -> None:
    """The order is for whoever chooses first. If the turn changed on the way, both would turn back again and again."""
    simulator = stage(["X..", "G.."], [{"cell": (0, 1)}, {"cell": (0, 2)}], [[0]])
    dispatcher, goals = DISPATCHERS.build(Component(name="nearest")), Goals.allocate(1, 2)
    dispatcher.reset(simulator)
    chosen = list[list[int]]()
    for _ in range(20):
        dispatcher.assign(simulator, goals)
        chosen.append(goals.task[0].tolist())
        simulator.step(np.zeros((1, 2), np.uint8), StepArrays())
    assert sorted(chosen[0]) == [Task.IDLE, Task.FETCH]
    assert chosen == chosen[:1] * 20


def test_it_only_works_out_ways_to_places_of_the_map(
    drawn_maps: dict[str, WarehouseMap], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A shelf in the air is in a different cell every step, and nobody can be sent for it."""
    asked, distances = set[tuple[int, int]](), _core.distances

    def spy(flags: NDArray[np.uint8], goal: tuple[int, int], *, loaded: bool, turns: bool) -> NDArray[np.uint16]:
        asked.add(goal)
        return distances(flags, goal, loaded=loaded, turns=turns)

    monkeypatch.setattr(_core, "distances", spy)
    floor = drawn_maps["open"]
    simulator = SIMULATORS.build(Component(name="reference"))(Rules(robots=3, open_orders=4), Batch(), [floor])
    simulator.reset(StepArrays())
    dispatcher = DISPATCHERS.build(Component(name="nearest"))
    controller = CONTROLLERS.build(Component(name="uncoordinated"))
    dispatcher.reset(simulator)
    controller.reset(simulator)
    goals, actions, carried = Goals.allocate(1, 3), np.zeros((1, 3), np.uint8), set[tuple[int, int]]()
    for _ in range(60):
        dispatcher.assign(simulator, goals)
        controller.act(simulator, StepArrays(), goals, actions)
        simulator.step(actions, StepArrays())
        loads = simulator.state.loads[0]
        carried |= {simulator.layout.position(cell) for cell in simulator.state.cells[0, loads != NONE].tolist()}
    aisles = {(int(row), int(column)) for row, column in np.argwhere(floor.flags == 0)}
    assert carried & aisles
    assert not asked & aisles


@pytest.mark.parametrize("robots", [2, 3])
def test_no_robot_chooses_first_for_being_who_it_is(robots: int) -> None:
    """One order, and robots that wait side by side: over many episodes, each gets it as often as the others."""
    floor = WarehouseMap.from_rows("one", ["X" + "." * 6, "G......"])
    rules = Rules(robots=robots, open_orders=1, arrivals_per_step=0.0)
    simulator = SIMULATORS.build(Component(name="reference"))(rules, Batch(envs=300), [floor])
    simulator.reset(StepArrays())
    for env in range(300):

        def gather(state: dict[str, Any]) -> None:
            state |= {"orders": [[0]], "created": 1}
            for robot, column in zip(state["robots"], (1, 2, 3), strict=False):
                robot |= {"cell": (0, column), "heading": Heading.WEST}

        rearrange(simulator, env, gather)
    dispatcher = DISPATCHERS.build(Component(name="nearest"))
    dispatcher.reset(simulator)
    goals = Goals.allocate(300, robots)
    dispatcher.assign(simulator, goals)
    shares = (goals.task == Task.FETCH).mean(axis=0)
    assert (goals.task == Task.FETCH).sum(axis=1).tolist() == [1] * 300
    np.testing.assert_allclose(shares, 1 / robots, atol=5 * (1 / robots * (1 - 1 / robots) / 300) ** 0.5)
