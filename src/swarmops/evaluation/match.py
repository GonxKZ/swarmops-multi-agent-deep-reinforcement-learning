"""A suite and who plays it: from the scenarios to the rows."""

from swarmops.contracts.config import Component
from swarmops.contracts.control import Controller, Weights
from swarmops.contracts.evaluation import EpisodeRow, EpisodeTrace, Players, Suite
from swarmops.contracts.simulation import Simulator
from swarmops.controllers import CONTROLLERS
from swarmops.dispatchers import DISPATCHERS
from swarmops.evaluation.metrics import METRICS
from swarmops.evaluation.runner import play
from swarmops.maps.catalogue import open_suite
from swarmops.simulators import SIMULATORS


class Match:
    """`batch` warehouses at once, or all of them. Neither that nor the threads change a row.

    Whatever is wrong with the suite or with the players shows here, before anybody plays. `controller` is for a policy
    that has no file to build it from, because it is being trained: then `players.controller` only says what to call it.
    """

    def __init__(  # noqa: PLR0913 - the last three say how it is played, not what
        self,
        suite: Suite,
        players: Players,
        controller: Controller | None = None,
        *,
        batch: int | None = None,
        threads: int = 1,
        final: bool = False,
    ) -> None:
        self._total = len(suite.maps) * suite.episodes_per_map
        self.suite, self.batch, self.threads = suite, self._total if batch is None else batch, threads
        self._factory, self._final = SIMULATORS.build(players.simulator), final
        self.rules_version = self._open(0, min(self.batch, 1)).rules_version
        self._dispatcher = DISPATCHERS.build(players.dispatcher)
        name = players.controller
        if controller is None:
            controller, name = CONTROLLERS.build(name), CONTROLLERS.describe(name)
        self._controller = controller
        self.players = Players(
            simulator=SIMULATORS.describe(players.simulator),
            dispatcher=DISPATCHERS.describe(players.dispatcher),
            controller=name,
        )
        # The time of a batch is not the time that it takes to decide in one warehouse.
        names = [name for name in METRICS.names() if name != "latency" or self.batch == self.threads == 1]
        self._metrics = [METRICS.build(Component(name=name)) for name in names]

    @property
    def weights(self) -> Weights | None:
        return self._controller.weights

    def play(self) -> list[EpisodeRow]:
        """One row for each scenario, in order, with all that the metrics say of it."""
        rows: list[EpisodeRow] = []
        for first in range(0, self._total, self.batch):
            simulator = self._open(first, min(self.batch, self._total - first))
            for trace in play(simulator, self._dispatcher, self._controller, self.suite):
                rules, metrics = trace.rules.fingerprint(), self._measure(trace)
                rows.append(
                    EpisodeRow(
                        scenario=trace.scenario,
                        players=self.players,
                        weights=self.weights,
                        rules_fingerprint=rules,
                        metrics=metrics,
                    )
                )
        return rows

    def _open(self, first: int, count: int) -> Simulator:
        if count < 1:
            raise ValueError("at least one warehouse has to play")
        return open_suite(self.suite, self._factory, first=first, count=count, threads=self.threads, final=self._final)

    def _measure(self, trace: EpisodeTrace) -> dict[str, float]:
        values: dict[str, float] = {}
        for metric in self._metrics:
            found = metric(trace)
            if repeated := values.keys() & found.keys():
                raise ValueError(f"{', '.join(sorted(repeated))}: it is measured twice")
            values |= found
        return values
