"""What the time goes into."""

from evaluation.scenes import measure, scene

from swarmops.contracts.grid import Action, Event, Task


def test_the_share_of_each_task() -> None:
    tasks = [
        [Task.FETCH, Task.IDLE],
        [Task.FETCH, Task.IDLE],
        [Task.DELIVER, Task.CHARGE],
        [Task.STOW, Task.CHARGE],
        [Task.CHARGE, Task.FETCH],  # after the last step nobody does anything
    ]
    actions = [
        [Action.FORWARD, Action.WAIT],
        [Action.WAIT, Action.WAIT],  # the only one that waits with something to do
        [Action.WAIT, Action.FORWARD],
        [Action.LEFT, Action.WAIT],
    ]
    events = [[0, 0], [0, 0], [Event.BUSY, 0], [0, Event.CHARGING]]
    trace = scene(["XX..G"], [[(0, 1), (0, 2)]] * 5, tasks=tasks, actions=actions, events=events)
    assert measure("tasks", trace) == {
        "time_idle": 2 / 8,
        "time_fetch": 2 / 8,
        "time_deliver": 1 / 8,
        "time_stow": 1 / 8,
        "time_charge": 2 / 8,
        "time_waiting": 1 / 8,
    }


def test_a_robot_with_nothing_to_do() -> None:
    values = measure("tasks", scene(["XX..G"], [[(0, 1)]] * 5))
    assert values["time_idle"] == 1
    assert values["time_waiting"] == 0
