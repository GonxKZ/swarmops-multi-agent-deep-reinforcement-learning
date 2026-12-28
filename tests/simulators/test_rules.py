"""What a step does besides moving, on warehouses small enough to follow by hand."""

from collections.abc import Callable
from functools import partial
from typing import Any

import pytest
from hypothesis import given, settings
from strategies import Game, games

from swarmops.contracts.grid import Action, Counter, Event, Heading
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Batch, Energy, Rules
from swarmops.simulators.warehouse import Robot, Warehouse

WAIT, FORWARD, LEFT, RIGHT, TOGGLE = Action
NOTHING = Event(0)


def open_row(plan: str, **rules: Any) -> tuple[Warehouse, list[Robot]]:
    """A warehouse of a single row where no order comes in. Its robots start in the first columns, looking east."""
    settings: dict[str, Any] = {"robots": 1, "open_orders": 2, "arrivals_per_step": 0.0, **rules}
    warehouse = Warehouse(Rules(**settings), WarehouseMap.from_rows("row", [plan]), Batch(), env=0)
    for column, robot in enumerate(warehouse.robots):
        robot.cell, robot.heading = (0, column), Heading.EAST
    return warehouse, warehouse.robots


def totals(robot: Robot) -> dict[Counter, int]:
    return {counter: robot.totals[counter] for counter in Counter if robot.totals[counter]}


def test_a_whole_errand() -> None:
    """Lift the shelf, take it to the station, deliver, bring it back and put it down."""
    warehouse, [robot] = open_row("X.G")
    warehouse.orders[0], warehouse.created = [0], 1
    for action, event, wait, shelf in [
        (TOGGLE, Event.LIFTED, 0, 0),
        (FORWARD, Event.MOVED, 0, 1),
        (FORWARD, Event.MOVED | Event.DELIVERED, 3, 2),  # born with the episode, delivered in the third step
        (LEFT, Event.TURNED, 0, 2),
        (LEFT, Event.TURNED, 0, 2),
        (FORWARD, Event.MOVED, 0, 1),
        (TOGGLE, NOTHING, 0, 1),  # an aisle is no place for a shelf
        (FORWARD, Event.MOVED, 0, 0),
        (TOGGLE, Event.STOWED, 0, 0),
    ]:
        warehouse.step([action])
        assert (robot.events, robot.wait, warehouse.shelves) == (event, wait, [(0, shelf)])
    assert robot.load is None
    assert (warehouse.clock, warehouse.created, warehouse.delivered, warehouse.orders) == (9, 1, 1, [[]])
    assert totals(robot) == {
        Counter.DELIVERED: 1,
        Counter.MOVED_LOADED: 4,
        Counter.TURNED: 2,
        Counter.TOGGLED: 2,
        Counter.WAITED: 1,  # the attempt in the aisle
    }


def test_lifting_and_serving_take_their_time() -> None:
    warehouse, [robot] = open_row("XG", lift_steps=3, service_steps=2)
    warehouse.orders[0], warehouse.created = [0, 1], 2
    for event, wait, busy in [
        (Event.LIFTED, 0, 2),
        (Event.BUSY, 0, 1),
        (Event.BUSY, 0, 0),
        (Event.MOVED | Event.DELIVERED, 4, 2),  # the oldest order of the shelf
        (Event.BUSY, 0, 1),
        (Event.BUSY | Event.DELIVERED, 5, 2),  # the station is done with the first one, and serves the next
    ]:
        warehouse.step([TOGGLE if robot.load is None else FORWARD])
        assert (robot.events, robot.wait, robot.busy) == (event, wait, busy)


def test_energy_pays_for_what_was_done() -> None:
    energy = Energy(capacity=9, wait=1, move=2, move_loaded=3, turn=1, toggle=2, charge=5)
    warehouse, [robot] = open_row("XC.G", energy=energy)
    robot.heading = Heading.WEST
    for action, event, left in [
        (FORWARD, Event.HIT_WALL, 8),  # it stays, and pays for waiting
        (TOGGLE, Event.LIFTED, 6),
        (TOGGLE, Event.STOWED, 4),
        (RIGHT, Event.TURNED, 3),
        (RIGHT, Event.TURNED, 2),
        (FORWARD, Event.MOVED, 0),
        (FORWARD, Event.DEPLETED | Event.CHARGING, 5),
        (WAIT, Event.CHARGING, 9),
        (WAIT, Event.CHARGING, 9),  # full: it recovers what it pays
        (TOGGLE, NOTHING, 7),  # there is no shelf, but the lift goes up all the same
    ]:
        warehouse.step([action])
        assert (robot.events, robot.energy) == (event, left)
    assert robot.totals[Counter.ENERGY_SPENT] == 1 + 2 + 2 + 1 + 1 + 2 + 0 + 1 + 1 + 2
    assert robot.totals[Counter.ENERGY_CHARGED] == 5 + 5 + 1


def test_a_loaded_robot_needs_more_energy_to_move() -> None:
    warehouse, [robot] = open_row("X.G", energy=Energy(capacity=5, move=2, move_loaded=3, toggle=1))
    for action, event, left in [(TOGGLE, Event.LIFTED, 4), (FORWARD, Event.MOVED, 1), (FORWARD, Event.DEPLETED, 1)]:
        warehouse.step([action])
        assert (robot.events, robot.energy) == (event, left)


def test_a_robot_that_cannot_leave_its_charger_does_not_charge() -> None:
    warehouse, [robot] = open_row("C#XG", energy=Energy(capacity=9, wait=1, charge=5))
    for action, event, left in [(FORWARD, Event.HIT_WALL, 8), (WAIT, Event.CHARGING, 9)]:
        warehouse.step([action])
        assert (robot.events, robot.energy) == (event, left)


def test_a_tie_is_drawn_again_in_every_step() -> None:
    warehouse, robots = open_row("...XG", robots=2)
    winners = set[int]()
    for _ in range(40):
        for robot, column, heading in zip(robots, (0, 2), (Heading.EAST, Heading.WEST), strict=True):
            robot.cell, robot.heading = (0, column), heading
        warehouse.step([FORWARD, FORWARD])
        winners.update(number for number, robot in enumerate(robots) if Event.MOVED in robot.events)
    assert winners == {0, 1}


def test_each_robot_breaks_down_on_its_own() -> None:
    warehouse, robots = open_row("....XG", robots=4, fault_probability=0.5)
    together = set[int]()
    for _ in range(40):
        warehouse.step([WAIT] * 4)
        together.add(sum(Event.FAULT in robot.events for robot in robots))
    assert together & {1, 2, 3}  # with one draw for all, it would be nobody or everybody


def test_a_robot_that_breaks_down_stops_obeying() -> None:
    warehouse, [robot] = open_row("X.G", fault_probability=1 - 2**-53, fault_steps=2)
    for event, busy in [(Event.FAULT | Event.BUSY, 1), (Event.BUSY, 0), (Event.FAULT | Event.BUSY, 1)]:
        warehouse.step([FORWARD])
        assert (robot.events, robot.busy, robot.cell) == (event, busy, (0, 0))


def test_faults_come_as_often_as_the_rules_say() -> None:
    steps = 4000
    warehouse, [robot] = open_row("X.G", fault_probability=0.25, episode_steps=steps)
    faults = 0
    for _ in range(steps):
        warehouse.step([WAIT])
        faults += Event.FAULT in robot.events
    assert faults / steps == pytest.approx(0.25, abs=5 * (0.25 * 0.75 / steps) ** 0.5)


def test_an_action_that_does_not_exist_is_waiting() -> None:
    warehouse, [robot] = open_row("X.G")
    warehouse.step([9])
    assert robot.events == Event.INVALID
    assert totals(robot) == {Counter.WAITED: 1}


def test_every_step_of_a_robot_counts_once() -> None:
    """One column says what became of each step, so that they add up to the episode."""
    outcomes = [c for c in Counter if c not in (Counter.DELIVERED, Counter.ENERGY_SPENT, Counter.ENERGY_CHARGED)]
    warehouse, robots = open_row(
        "X..XGX.",
        robots=4,
        fault_probability=0.1,
        fault_steps=2,
        energy=Energy(capacity=12, charge=6),
        episode_steps=60,
    )
    for t in range(60):
        warehouse.step([(t * 7 + a * 5) % 6 for a in range(4)])
    for robot in robots:
        assert sum(robot.totals[column] for column in outcomes) == 60


def test_orders_that_find_the_list_full_are_rejected() -> None:
    warehouse, _ = open_row("XXG", arrivals_per_step=3.0, open_orders=4)
    for _ in range(5):
        warehouse.step([WAIT])
    pending = sorted(born for orders in warehouse.orders for born in orders)
    assert len(pending) == 4
    assert pending[0] >= 1  # what comes in during a step exists from the next one on
    assert warehouse.created == 4 + warehouse.rejected
    assert warehouse.rejected > 0


def test_a_delivery_opens_the_next_order_and_never_for_the_same_shelf() -> None:
    warehouse, [robot] = open_row("XXG", arrivals_per_step=None, open_orders=1, reissue_lifted=True)
    asked = next(shelf for shelf, orders in enumerate(warehouse.orders) if orders)
    robot.cell = (0, asked)
    warehouse.step([TOGGLE])
    while not robot.wait:
        warehouse.step([FORWARD])
    assert warehouse.orders[asked] == []
    assert warehouse.orders[1 - asked] == [warehouse.clock]
    assert (warehouse.created, warehouse.delivered) == (2, 1)


def test_stations_are_served_in_reading_order() -> None:
    """The next request of the last one may ask for the shelf of the first one, and not the other way round."""
    floor, asked = WarehouseMap.from_rows("row", ["XXXXG.G"]), set[int]()
    rules = Rules(robots=2, open_orders=2, reissue_lifted=True)
    for env in range(20):
        warehouse = Warehouse(rules, floor, Batch(), env)
        last, first = warehouse.robots
        warehouse.orders, warehouse.shelves = [[0], [0], [], []], [(0, 4), (0, 6), (0, 2), (0, 3)]
        first.cell, first.load, last.cell, last.load = (0, 4), 0, (0, 6), 1
        warehouse.step([WAIT, WAIT])
        assert warehouse.delivered == 2
        asked.update(shelf for shelf, orders in enumerate(warehouse.orders) if orders)
    assert asked == {0, 2, 3}


@pytest.mark.parametrize("reissue", [True, False])
def test_only_rware_asks_for_a_shelf_that_a_robot_carries(*, reissue: bool) -> None:
    floor, asked = WarehouseMap.from_rows("row", ["XXX.G"]), set[int]()
    rules = Rules(robots=2, open_orders=1, reissue_lifted=reissue)
    for env in range(20):
        warehouse = Warehouse(rules, floor, Batch(), env)
        first, second = warehouse.robots
        warehouse.orders = [[0], [], []]
        warehouse.shelves = [(0, 4), (0, 3), (0, 2)]
        first.cell, first.load, second.cell, second.load = (0, 4), 0, (0, 3), 1
        warehouse.step([WAIT, WAIT])
        assert Event.DELIVERED in first.events
        asked.update(shelf for shelf, orders in enumerate(warehouse.orders) if orders)
    assert asked == ({1, 2} if reissue else {2})


def test_the_digest_notices_every_change() -> None:
    def digest(change: Callable[[Warehouse, Robot], object]) -> int:
        warehouse, [robot] = open_row("XX.G", energy=Energy(capacity=9))
        warehouse.orders[1] = [0]
        change(warehouse, robot)
        return warehouse.digest()

    changes: list[Callable[[Warehouse, Robot], object]] = [
        lambda _w, _r: None,
        lambda _, robot: setattr(robot, "cell", (0, 2)),
        lambda _, robot: setattr(robot, "heading", Heading.WEST),
        lambda _, robot: setattr(robot, "energy", 8),
        lambda _, robot: setattr(robot, "busy", 1),
        lambda _, robot: setattr(robot, "load", 0),
        lambda warehouse, _: warehouse.shelves.reverse(),
        lambda warehouse, _: warehouse.orders.reverse(),
        lambda warehouse, _: warehouse.orders[1].append(4),
        *(partial(_set, name) for name in ("clock", "drawn", "created", "delivered", "rejected")),
    ]
    assert len({digest(change) for change in changes}) == len(changes)


def _set(name: str, warehouse: Warehouse, _: Robot) -> None:
    setattr(warehouse, name, 7)


@settings(deadline=None)
@given(game=games())
def test_the_digest_says_for_which_shelf_each_order_is(game: Game) -> None:
    """At the end of any episode, hand each pending order over to every other shelf, one at a time."""
    warehouse = Warehouse(game.rules, game.maps[0], game.batch, game.batch.first_env)
    for actions in game.actions[:, 0].tolist():
        warehouse.step(actions)
    pending = warehouse.orders
    lists = {tuple(map(tuple, pending))}
    for shelf, orders in enumerate(pending):
        for born in set(orders):
            for other in range(len(pending)):
                moved = [list(some) for some in pending]
                moved[shelf].remove(born)
                moved[other] = sorted([*moved[other], born])
                lists.add(tuple(map(tuple, moved)))
    digests = set[int]()
    for some in lists:
        warehouse.orders = [list(orders) for orders in some]
        digests.add(warehouse.digest())
    assert len(digests) == len(lists)
