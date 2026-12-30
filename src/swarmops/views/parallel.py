"""One warehouse and its robots, with the parallel interface of PettingZoo."""

from typing import Any, cast

import numpy as np
from gymnasium.spaces import Box, Dict, Discrete, Space
from numpy.typing import NDArray
from pettingzoo import ParallelEnv  # pyright: ignore[reportMissingTypeStubs] - it has its types inside

from swarmops.contracts.config import Component
from swarmops.contracts.control import ObservationSpec
from swarmops.contracts.evaluation import Suite
from swarmops.contracts.grid import Action, Heading
from swarmops.contracts.simulation import Simulator
from swarmops.views.vector import Arrays, WarehouseVectorEnv


class WarehouseParallelEnv(ParallelEnv[str, Arrays, int]):
    """One scenario of a suite. Its robots are `robot_0`, `robot_1` and so on.

    Each one gets its part of what `WarehouseVectorEnv` shows, and here everything is a copy. `infos` has its
    `action_mask`, and its reward is what it delivers itself. They all play until the time is up, and then nobody is
    left in `agents`.
    """

    metadata: dict[str, Any] = {"name": "swarmops_v0", "render_modes": []}  # noqa: RUF012 - PettingZoo declares it so
    render_mode = None

    def __init__(  # noqa: PLR0913 - only the first one is needed
        self,
        suite: Suite,
        scenario: int = 0,
        *,
        spec: ObservationSpec | None = None,
        simulator: Component | None = None,
        dispatcher: Component | None = None,
        final: bool = False,
    ) -> None:
        self._one = WarehouseVectorEnv(
            suite, 1, first=scenario, spec=spec, simulator=simulator, dispatcher=dispatcher, final=final
        )
        self._started = False
        self.agents: list[str] = []
        self.possible_agents = [f"robot_{number}" for number in range(suite.rules.robots)]
        team = cast("Dict", self._one.single_observation_space)
        self._sees: dict[str, Any] = {
            robot: Dict({name: _of_one(space) for name, space in team.items()}) for robot in self.possible_agents
        }
        self._does: dict[str, Any] = {robot: Discrete(len(Action)) for robot in self.possible_agents}
        self.state_space = self._limits()

    @property
    def simulator(self) -> Simulator:
        return self._one.simulator

    def observation_space(self, agent: str) -> Space[Arrays]:
        return self._sees[agent]

    def action_space(self, agent: str) -> Space[int]:
        return self._does[agent]

    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Arrays], dict[str, dict[str, Any]]]:
        """Start the next episode or, with a `seed`, the first one with that seed. There are no options."""
        observation, info = self._one.reset(seed=seed)
        self._started, self.agents = True, self.possible_agents.copy()
        return self._share(observation), self._share(info)

    def step(
        self, actions: dict[str, int]
    ) -> tuple[dict[str, Arrays], dict[str, float], dict[str, bool], dict[str, bool], dict[str, dict[str, Any]]]:
        robots = self.agents
        if not robots:
            raise RuntimeError("nobody is playing: call `reset`")
        if wrong := [name for name in {*robots, *actions} if name not in robots or not self._valid(name, actions)]:
            raise ValueError(
                f"every robot takes an action from 0 to {len(Action) - 1}: look at {', '.join(sorted(wrong))}"
            )
        batch = np.array([[actions[robot] for robot in robots]], np.int64)
        observation, _, _, truncated, info = self._one.step(batch)
        reward, over = info.pop("robot_reward")[0].tolist(), bool(truncated[0])
        shared = self._share(observation), self._share(info)
        if over:
            self.agents = []
        rewards = dict(zip(robots, reward, strict=True))
        return shared[0], rewards, dict.fromkeys(robots, False), dict.fromkeys(robots, over), shared[1]

    def state(self) -> NDArray[np.int32]:
        """Everything that changes in the warehouse. Its plan is not here, because it is always the same.

        First, six numbers per robot: row, column, heading, shelf or -1, energy, and steps that it is still busy. Then
        three per shelf: row, column, and how long its oldest order has waited, or -1. If another plan of the suite has
        more shelves, those that are missing here are three times -1.
        """
        if not self._started:
            raise RuntimeError("there is no episode to look at: call `reset`")
        view, layout = self.simulator.state, self.simulator.layout

        def places(cells: NDArray[np.uint16]) -> list[NDArray[np.int64]]:
            there = _signed(cells)
            return [np.where(there < 0, -1, part - layout.border) for part in np.divmod(there, layout.stride)]

        robots = [*places(view.cells[0]), view.headings[0], _signed(view.loads[0]), view.energy[0], view.busy[0]]
        since = _signed(view.shelf_since[0])
        shelves = [*places(view.shelf_cells[0]), np.where(since < 0, -1, int(view.step[0]) - since)]
        return np.concatenate([np.stack(robots, axis=1), np.stack(shelves, axis=1)], axis=None).astype(np.int32)

    def _limits(self) -> Box:
        """The space of `state`."""
        layout, rules, shelves = self.simulator.layout, self.simulator.rules, self.simulator.state.shelf_cells.shape[1]
        place = (layout.height - 1, layout.width - 1)
        energy = rules.energy.capacity or 1  # PettingZoo does not like a number that is always 0
        robot = (*place, max(Heading), shelves - 1, energy, np.iinfo(np.uint16).max)
        low = [0, 0, 0, -1, 0, 0] * rules.robots + [-1] * 3 * shelves
        high = [*robot * rules.robots, *(*place, rules.episode_steps) * shelves]
        return Box(np.array(low, np.int32), np.array(high, np.int32), dtype=np.int32)

    def _valid(self, robot: str, actions: dict[str, int]) -> bool:
        return robot in actions and self._does[robot].contains(actions[robot])

    def _share(self, arrays: Arrays) -> dict[str, Arrays]:
        """To each robot, a copy of its part."""
        return {
            robot: {name: array[0, number].copy() for name, array in arrays.items()}
            for number, robot in enumerate(self.agents)
        }


def _of_one(space: Any) -> Box:
    """The space of a robot, out of that of all the robots of a warehouse."""
    return Box(space.low[0], space.high[0], dtype=space.dtype)


def _signed(array: NDArray[Any]) -> NDArray[np.int64]:
    """With -1 for nothing, which in the state is the highest number of each type."""
    return np.where(array == np.iinfo(array.dtype).max, -1, array.astype(np.int64))
