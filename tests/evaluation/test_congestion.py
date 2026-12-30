"""How the traffic flows."""

import pytest
from evaluation.scenes import measure, scene

from swarmops.contracts.evaluation import EpisodeTrace
from swarmops.contracts.grid import NONE, Event, Task

# Eight cells. One cell wide: those between two shelves, or between a shelf and the edge. The station touches two more.
PLAN = ["X.X.", "...G"]


def test_density_flow_and_speed_of_each_zone() -> None:
    way = [[(0, 1)], [(1, 1)], [(1, 2)], [(1, 3)], [(1, 3)]]
    events = [[Event.MOVED], [Event.MOVED], [Event.MOVED], [0]]
    assert measure("congestion", scene(PLAN, way, events=events)) == pytest.approx(
        {
            "density": 4 / (8 * 4),
            "flow": 3 / (8 * 4),
            "speed": 3 / 4,
            "aisle_density": 2 / (4 * 4),  # it was in (0, 1) and in (1, 2)
            "aisle_flow": 2 / (4 * 4),
            "aisle_speed": 1,
            "station_density": 2 / (3 * 4),  # in (1, 2) and in the station
            "station_flow": 1 / (3 * 4),
            "station_speed": 1 / 2,
        }
    )


def test_a_zone_without_robots_has_no_speed_and_a_map_without_the_zone_has_nothing() -> None:
    alone = measure("congestion", scene(PLAN, [[(1, 0)]] * 3))
    assert alone["station_density"] == alone["station_flow"] == 0
    assert "station_speed" not in alone
    wide = measure("congestion", scene(["X....", ".....", "....G"], [[(1, 1)]] * 3))
    assert not [name for name in wide if name.startswith("aisle")]


def a_round_trip(**rules: int) -> EpisodeTrace:
    """Out for a shelf, with it to the station, and back to leave it: 5, 10 and 6 steps, and then nothing to do."""
    tasks = [Task.FETCH] * 5 + [Task.DELIVER] * 10 + [Task.STOW] * 6 + [Task.IDLE] * 3
    events, remaining = [[0] for _ in range(23)], [[0] for _ in range(24)]
    events[4], events[14], events[20] = [Event.LIFTED], [Event.DELIVERED], [Event.STOWED]
    remaining[0], remaining[2], remaining[5], remaining[15] = [12], [9], [8], [5]
    return scene(
        PLAN,
        [[(1, 0)]] * 24,
        tasks=[[task] for task in tasks],
        loads=[[0 if 5 <= t <= 20 else NONE] for t in range(24)],
        goals=[[(0, 0)]] * 5 + [[(1, 3)]] * 10 + [[(0, 0)]] * 6 + [[None]] * 3,
        events=events,
        remaining=remaining,
        orders=[[0, 0, 15, 0]],
        rules=rules,
    )


def test_how_much_longer_the_trips_take() -> None:
    """Fifteen steps for one that needed twelve, and six for one that needed five."""
    assert measure("congestion", a_round_trip())["trip_delay"] == pytest.approx((15 + 6) / (12 + 5))


def test_a_trip_starts_when_the_robot_gets_its_last_order() -> None:
    trace = a_round_trip()
    trace.goals[:2] = trace.layout.cell(0, 2)  # for two steps it went for another shelf
    assert measure("congestion", trace)["trip_delay"] == pytest.approx((13 + 6) / (9 + 5))


def test_a_nearer_place_to_leave_the_shelf_is_not_another_trip() -> None:
    trace = a_round_trip()
    trace.goals[18:21] = trace.layout.cell(0, 2)
    assert measure("congestion", trace) == measure("congestion", a_round_trip())


def test_a_shelf_that_nobody_had_asked_for_goes_back_in_a_trip_of_its_own() -> None:
    """On its way to one, the robot has lifted another. It never gets to the first one, so that trip does not end."""
    trace = a_round_trip()
    trace.tasks[5:21], trace.events[14] = Task.STOW, 0
    assert measure("congestion", trace)["trip_delay"] == pytest.approx(16 / 8)


def test_an_order_for_the_shelf_that_it_carries_is_another_trip() -> None:
    """With `reissue_lifted` the station asks again for a shelf that has not gone back."""
    trace = a_round_trip()
    trace.tasks[8:15] = Task.STOW
    trace.tasks[12:15] = Task.DELIVER
    trace.remaining[12] = 2
    assert measure("congestion", trace)["trip_delay"] == pytest.approx((3 + 6) / (2 + 5))


def test_two_deliveries_in_a_row_are_two_trips() -> None:
    """The order for the shelf that it has just delivered comes at once, and the robot is still in the station."""
    trace = a_round_trip()
    trace.tasks[15], trace.remaining[15], trace.remaining[16] = Task.DELIVER, 0, 5
    trace.events[15] = Event.DELIVERED
    assert measure("congestion", trace)["trip_delay"] == pytest.approx((15 + 1 + 5) / (12 + 0 + 5))


def test_the_steps_in_which_a_robot_does_not_obey_are_not_traffic() -> None:
    """Lifting takes three steps here: one that the robot asks for, and two more. What was left counted all three."""
    trace = a_round_trip(lift_steps=3)
    trace.events[5:7] |= int(Event.BUSY)
    assert measure("congestion", trace)["trip_delay"] == pytest.approx((13 + 6) / (12 - 2 + 5 - 2))


def test_nobody_has_finished_a_trip() -> None:
    assert "trip_delay" not in measure("congestion", scene(PLAN, [[(1, 0)]] * 3, tasks=Task.FETCH, remaining=4))
