"""Several places say the same thing, and they have to agree: the metrics, the events, the orders and the simulator."""

import numpy as np
import pytest
from evaluation.scenes import measure
from hypothesis import HealthCheck, given, settings
from recording import Restless, open_game
from strategies import Game, games

from swarmops.contracts.config import Component
from swarmops.contracts.grid import CANCELLED, Counter, Event
from swarmops.dispatchers import DISPATCHERS
from swarmops.evaluation.runner import play

CAUSES = {
    "cancelled_wall": Counter.HIT_WALL,
    "cancelled_shelf": Counter.HIT_SHELF,
    "cancelled_race": Counter.LOST_RACE,
    "cancelled_swap": Counter.SWAP,
    "cancelled_queue": Counter.QUEUED,
    "cancelled_drag": Counter.DRAGGED,
}


@settings(deadline=None, max_examples=60, suppress_health_check=[HealthCheck.too_slow])
@given(game=games(maps=2, envs=2))
def test_the_metrics_say_the_same_as_the_simulator(game: Game) -> None:
    simulator, suite = open_game(game)
    traces = list(play(simulator, DISPATCHERS.build(Component(name="nearest")), Restless(), suite))
    for trace, counters in zip(traces, simulator.state.counters.astype(int), strict=True):
        totals = counters.sum(axis=0)
        values = {
            name: value for kind in ("throughput", "sharing", "effort") for name, value in measure(kind, trace).items()
        }
        cancelled = measure("cancellations", trace)

        delivered = counters[:, Counter.DELIVERED].tolist()
        assert values["deliveries"] == sum(delivered)
        assert values["deliveries"] == np.count_nonzero(trace.events & Event.DELIVERED)
        assert values["deliveries"] == np.count_nonzero(trace.orders[:, 2] >= 0)
        assert [values[f"delivered_by_{robot}"] for robot in range(len(delivered))] == delivered

        assert {name: cancelled[name] for name in CAUSES} == {name: totals[column] for name, column in CAUSES.items()}
        assert sum(cancelled[name] for name in CAUSES) == cancelled["cancelled"]
        assert cancelled["cancelled"] == np.count_nonzero(trace.events & CANCELLED)

        moved = totals[Counter.MOVED_EMPTY] + totals[Counter.MOVED_LOADED]
        assert values["cells_moved"] == moved == cancelled["advances"] - cancelled["cancelled"]
        assert values.get("energy_spent", 0) == totals[Counter.ENERGY_SPENT]
        assert sum(value for name, value in measure("tasks", trace).items() if name != "time_waiting") == pytest.approx(
            1
        )
