"""A controller in a warehouse of the reference, with a dispatcher that is always the same one."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from pydantic import JsonValue

from swarmops.contracts.config import Component
from swarmops.contracts.control import Controller, Goals
from swarmops.contracts.grid import Counter
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Batch, Rules, StepArrays
from swarmops.controllers import CONTROLLERS
from swarmops.dispatchers import DISPATCHERS
from swarmops.simulators import SIMULATORS


def build(name: str, **options: JsonValue) -> Controller:
    return CONTROLLERS.build(Component(name=name, options=options))


class Match:
    def __init__(
        self,
        controller: Controller,
        rules: Rules,
        batch: Batch,
        maps: Sequence[WarehouseMap],
        *,
        simulator: str = "reference",
    ) -> None:
        self.simulator = SIMULATORS.build(Component(name=simulator))(rules, batch, maps)
        self.controller, self._dispatcher = controller, DISPATCHERS.build(Component(name="nearest"))
        self.step = StepArrays.allocate(batch.envs, rules.robots, rules.sensor_range)
        self.goals = Goals.allocate(batch.envs, rules.robots)
        self.actions = np.zeros((batch.envs, rules.robots), np.uint8)
        self.simulator.reset(self.step)
        self._dispatcher.reset(self.simulator)
        self.controller.reset(self.simulator)

    @property
    def events(self) -> NDArray[np.uint32]:
        """[E, A]: of the last step."""
        assert self.step.events is not None
        return self.step.events

    @property
    def delivered(self) -> NDArray[np.int64]:
        """[E]"""
        return self.simulator.state.counters[..., Counter.DELIVERED].sum(axis=1, dtype=np.int64)

    def decide(self) -> NDArray[np.uint8]:
        self._dispatcher.assign(self.simulator, self.goals)
        self.controller.act(self.simulator, self.step, self.goals, self.actions)
        return self.actions

    def play(self, steps: int) -> None:
        for _ in range(steps):
            self.simulator.step(self.decide(), self.step)
