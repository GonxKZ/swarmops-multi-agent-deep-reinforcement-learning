"""What the work costs."""

import numpy as np
from evaluation.scenes import measure, scene

from swarmops.contracts.grid import NONE, Action, Event

WAIT, FORWARD, LEFT, _, TOGGLE = Action
COSTS = {"energy": {"capacity": 100, "wait": 1, "move": 2, "move_loaded": 3, "turn": 1, "toggle": 2, "charge": 20}}


def test_the_cells_of_all_the_robots_count() -> None:
    events = [
        [Event.MOVED, Event.MOVED],
        [Event.MOVED, Event.HIT_WALL],
        [Event.TURNED, Event.MOVED],
        [Event.DELIVERED, 0],
    ]
    one = scene(["XX..G"], [[(0, 1), (0, 2)]] * 5, events=events, orders=[[0, 0, 4, 0], [1, 0, -1, -1]])
    assert measure("effort", one) == {"cells_moved": 4, "cells_per_delivery": 4}


def test_each_action_costs_what_the_rules_say() -> None:
    steps = [
        (FORWARD, Event.MOVED, NONE, 2),
        (TOGGLE, Event.LIFTED, NONE, 2),
        (FORWARD, Event.MOVED, 0, 3),
        (FORWARD, Event.QUEUED, 0, 1),  # whoever could not advance has waited
        (LEFT, Event.TURNED, 0, 1),
        (TOGGLE, 0, 0, 2),  # it has gone up and down for nothing
        (LEFT, Event.BUSY, 0, 1),
        (5, Event.INVALID, 0, 1),
        (WAIT, Event.CHARGING, 0, 1),  # what it gains is not what it spends
        (WAIT, Event.DELIVERED, 0, 1),
    ]
    actions, events, loads, spent = zip(*steps, strict=True)
    trace = scene(
        ["XX..G"],
        [[(0, 2)]] * 11,
        actions=[[action] for action in actions],
        events=[[event] for event in events],
        loads=[[load] for load in (*loads, 0)],
        energy=50,
        orders=[[0, 0, 5, 0], [0, 5, 10, 0]],
        rules=COSTS,
    )
    values = measure("effort", trace)
    assert values["energy_spent"] == sum(spent) == 15
    assert values["energy_per_delivery"] == 7.5


def test_nobody_spends_what_it_does_not_have() -> None:
    trace = scene(["XX..G"], [[(0, 2)]] * 4, energy=[[2], [1], [0], [0]], rules=COSTS)
    assert measure("effort", trace)["energy_spent"] == 2


def test_without_deliveries_there_is_no_cost_for_each() -> None:
    assert measure("effort", scene(["XX..G"], [[(0, 2)]] * 4, rules=COSTS)) == {"cells_moved": 0, "energy_spent": 0}


def test_without_accounting_there_is_no_energy() -> None:
    trace = scene(["XX..G"], [[(0, 2)]] * 2, events=np.array([[Event.MOVED]]), orders=[[0, 0, 1, 0]])
    assert measure("effort", trace) == {"cells_moved": 1, "cells_per_delivery": 1}
