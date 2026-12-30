"""Many warehouses at once, with the interface of Gymnasium."""

from functools import partial
from typing import Any, Final

import numpy as np
from gymnasium.spaces import Box, Dict, MultiDiscrete, Space
from gymnasium.vector import AutoresetMode, VectorEnv
from gymnasium.vector.utils import batch_space
from numpy.typing import NDArray

from swarmops import dispatchers, simulators
from swarmops.contracts.config import Component
from swarmops.contracts.control import Goals, ObservationSpec
from swarmops.contracts.evaluation import Suite
from swarmops.contracts.grid import Action, Cell
from swarmops.contracts.simulation import Simulator, StepArrays
from swarmops.maps.catalogue import open_suite
from swarmops.observer import Observer

type Arrays = dict[str, NDArray[Any]]

_SHOWN: Final = ("window", "body", "marks", "route", "position")  # `allowed` goes apart, as `action_mask`


class WarehouseVectorEnv(VectorEnv[Arrays, NDArray[np.int64], NDArray[Any]]):
    """Some scenarios of a suite, each one in an environment. An action is one number per robot: those of `Action`.

    The observation has what `spec` asks for, by the names of `contracts.control.Observation`. **It is not a copy**: the
    next call writes over the same arrays. `info` has `action_mask`, [E, A, 5], with a 1 for the actions that would do
    something, and `robot_reward`, [E, A], with the orders that each robot has delivered in the step. The reward of an
    environment is the sum over its robots.

    An episode only ends because its time is up: it is `truncated`, and never `terminated`. No warehouse starts again by
    itself: `reset(options={"reset_mask": truncated})` starts the next episode of those that have finished.
    """

    metadata: dict[str, Any] = {  # noqa: RUF012 - Gymnasium declares it so
        "autoreset_mode": AutoresetMode.DISABLED,
        "render_modes": [],
    }
    observation_space: Space[Any]
    action_space: Space[Any]
    single_observation_space: Space[Any]
    single_action_space: Space[Any]

    def __init__(  # noqa: PLR0913 - only the first two are needed
        self,
        suite: Suite,
        num_envs: int,
        *,
        first: int = 0,
        spec: ObservationSpec | None = None,
        simulator: Component | None = None,
        dispatcher: Component | None = None,
        threads: int = 1,
        final: bool = False,
    ) -> None:
        self.num_envs, self._suite = num_envs, suite
        factory = simulators.SIMULATORS.build(simulator or Component(name=simulators.DEFAULT))
        self._open = partial(open_suite, factory=factory, first=first, count=num_envs, threads=threads, final=final)
        self._dispatcher = dispatchers.DISPATCHERS.build(dispatcher or Component(name=dispatchers.DEFAULT))
        self._spec = spec or ObservationSpec(sensor_range=suite.rules.sensor_range)
        self._prepare(suite)

        box = self.simulator.layout
        limits = {
            "window": (0, 2 * Cell.UNSEEN - 1),
            "route": (-128, 127),
            "position": (0, max(box.height, box.width) - 1),
        }
        self.single_observation_space = Dict(
            {
                name: Box(*limits.get(name, (0, 255)), array.shape[1:], array.dtype.type)
                for name, array in self._shown().items()
            }
        )
        self.single_action_space = MultiDiscrete([len(Action)] * suite.rules.robots)
        self.observation_space = batch_space(self.single_observation_space, num_envs)
        self.action_space = batch_space(self.single_action_space, num_envs)

    def _prepare(self, suite: Suite) -> None:
        """A simulator, and the memory where it writes."""
        self.simulator: Simulator = self._open(suite)
        shape, side = (self.num_envs, suite.rules.robots), 2 * suite.rules.sensor_range + 1
        self._reward, self._truncated = np.zeros(shape, np.float32), np.zeros(self.num_envs, np.bool_)
        self._step = StepArrays(
            window=np.zeros((*shape, side, side), np.uint16),
            allowed=np.zeros(shape, np.uint8),
            reward=self._reward,
            truncated=self._truncated,
        )
        self._goals = Goals.allocate(*shape)
        self._observer = Observer(self.simulator, self._spec)
        self._observation = self._observer.attach(self._step)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[Arrays, dict[str, Any]]:
        """Start the next episode of every warehouse, or only of those in `reset_mask`.

        The first call starts the scenarios of the suite. A `seed` starts them again with other draws, because it takes
        the place of the two seeds of the suite.
        """
        super().reset(seed=seed)
        mask = (options or {}).get("reset_mask")
        if seed is not None:
            if mask is not None:
                raise ValueError("a seed starts all the warehouses again: it does not go with `reset_mask`")
            self._prepare(self._suite.model_copy(update={"seed": seed, "demand_seed": seed}))
        mask = None if mask is None else np.asarray(mask)
        self.simulator.reset(self._step, mask)
        self._dispatcher.reset(self.simulator, mask)
        return self._look()

    def step(
        self, actions: NDArray[np.int64]
    ) -> tuple[Arrays, NDArray[Any], NDArray[np.bool_], NDArray[np.bool_], dict[str, Any]]:
        chosen = np.asarray(actions)
        if not self.action_space.contains(chosen):
            shape = (self.num_envs, self._suite.rules.robots)
            raise ValueError(f"the actions are an array of integers from 0 to {len(Action) - 1}, of shape {shape}")
        self.simulator.step(chosen.astype(np.uint8), self._step)
        observation, info = self._look()
        ended = np.zeros(self.num_envs, np.bool_)
        info["robot_reward"] = self._reward.copy()
        return observation, self._reward.sum(axis=1), ended, self._truncated.copy(), info

    def _look(self) -> tuple[Arrays, dict[str, Any]]:
        self._dispatcher.assign(self.simulator, self._goals)
        self._observer.complete(self._goals, self._observation)
        bits = self._observation.allowed[..., None] >> np.arange(len(Action), dtype=np.uint8)
        return self._shown(), {"action_mask": (bits & 1).astype(np.int8)}

    def _shown(self) -> Arrays:
        arrays = {name: getattr(self._observation, name) for name in _SHOWN}
        return {name: array for name, array in arrays.items() if array is not None}
