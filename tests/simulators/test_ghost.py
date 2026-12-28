"""Robots that go through each other, and through nothing else."""

from hypothesis import given, settings
from strategies import Game, games

from swarmops.contracts.config import Component
from swarmops.contracts.grid import Action, Event, Heading
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Batch, Rules, StepArrays
from swarmops.simulators import SIMULATORS
from swarmops.simulators.warehouse import Warehouse

WAIT, FORWARD, _, _, TOGGLE = Action


def two_robots(plan: str, columns: tuple[int, int], headings: tuple[Heading, Heading]) -> Warehouse:
    rules = Rules(robots=2, open_orders=4, arrivals_per_step=0.0)
    warehouse = Warehouse(rules, WarehouseMap.from_rows("row", [plan]), Batch(), env=0, solid=False)
    for robot, column, heading in zip(warehouse.robots, columns, headings, strict=True):
        robot.cell, robot.heading = (0, column), heading
    return warehouse


def test_two_robots_face_to_face_go_through_each_other() -> None:
    warehouse = two_robots("..XG", (0, 1), (Heading.EAST, Heading.WEST))
    for cells in ([(0, 1), (0, 0)], [(0, 2), (0, 0)]):  # and in the second step, one of them finds the wall
        warehouse.step([FORWARD, FORWARD])
        assert [robot.cell for robot in warehouse.robots] == cells
    assert [robot.events for robot in warehouse.robots] == [Event.MOVED, Event.HIT_WALL]


def test_only_one_of_them_lifts_the_shelf() -> None:
    warehouse = two_robots("X.G", (0, 0), (Heading.EAST, Heading.EAST))
    assert warehouse.useful() == [0b11111, 0b11111]
    warehouse.step([TOGGLE, TOGGLE])
    assert [(robot.events, robot.load) for robot in warehouse.robots] == [(Event.LIFTED, 0), (Event(0), None)]
    assert warehouse.useful() == [0b11111, 0b01111]  # a shelf in the air is nobody else's


def test_a_shelf_is_put_down_only_where_none_rests() -> None:
    warehouse = two_robots("XX.G", (0, 1), (Heading.EAST, Heading.WEST))
    warehouse.step([TOGGLE, TOGGLE])
    assert [robot.load for robot in warehouse.robots] == [0, 1]
    warehouse.step([WAIT, FORWARD])  # both in the first cell, each with its shelf
    warehouse.step([TOGGLE, TOGGLE])
    assert [(robot.events, robot.load) for robot in warehouse.robots] == [(Event.STOWED, None), (Event(0), 1)]
    assert warehouse.useful()[1] == 0b01101  # it looks at the wall
    warehouse.robots[1].cell, warehouse.shelves[1] = (0, 1), (0, 1)
    warehouse.step([WAIT, FORWARD])
    assert warehouse.robots[1].events == Event.HIT_SHELF


def test_a_station_serves_all_who_are_on_it() -> None:
    warehouse = two_robots("XXG", (2, 2), (Heading.EAST, Heading.EAST))
    warehouse.shelves, warehouse.orders = [(0, 2), (0, 2)], [[0], [0]]
    for shelf, robot in enumerate(warehouse.robots):
        robot.load = shelf
    warehouse.step([WAIT, WAIT])
    assert [(robot.events, robot.wait) for robot in warehouse.robots] == [(Event.DELIVERED, 1)] * 2


@settings(deadline=None)
@given(game=games().filter(lambda game: game.rules.robots == 1))
def test_alone_it_plays_like_the_reference(game: Game) -> None:
    played: list[list[int]] = []
    for name in ("reference", "ghost"):
        simulator = SIMULATORS.build(Component(name=name))(game.rules, game.batch, game.maps)
        simulator.reset(StepArrays())
        played.append([simulator.digest(0)])
        for actions in game.actions:
            simulator.step(actions, StepArrays())
            played[-1].append(simulator.digest(0))
    assert played[0] == played[1]
