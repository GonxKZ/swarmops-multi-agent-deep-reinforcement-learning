"""Observations drawn at random: no warehouse is behind them, and a network must not need one."""

from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from swarmops.contracts.control import Observation, ObservationSpec, Policy
from swarmops.contracts.grid import HEADING_SHIFT, Action, Cell
from swarmops.learning.types import Decision, Inputs, Learner, Sequences

BLOCKED = -128


def scene(spec: ObservationSpec, *shape: int, central: int = 0, seed: int = 0) -> Inputs:
    """What the robots of `shape`, [S, E, A] or [S, T, E, A], could see, with `central` numbers more for the critic."""
    random = torch.Generator().manual_seed(seed)

    def draw(low: int, high: int, *more: int) -> Tensor:
        return torch.randint(low, high + 1, (*shape, *more), generator=random)

    side = 2 * spec.sensor_range + 1
    middle = (..., spec.sensor_range, spec.sensor_range)
    heading = draw(0, 3)
    # Any combination of bits, with a heading only where there is a robot.
    code = draw(0, 63, side, side)
    robot = draw(0, 3, side, side) == 0
    robot[middle] = True
    faces = draw(0, 3, side, side)
    faces[middle] = heading
    code += robot * (Cell.ROBOT + (faces << HEADING_SHIFT))
    closer = draw(-3, 2, side * side)
    route = [draw(0, 4, 1), draw(-20, 20, 2), draw(0, 60, 1), torch.where(closer == -3, BLOCKED, closer)]
    return Inputs(
        window=code.short(),
        allowed=draw(0, 31).byte(),
        body=torch.stack([heading, draw(0, 1), draw(0, 255), draw(0, 5)], dim=-1).byte(),
        marks=(robot * draw(1, 255, side, side)).byte(),
        route=torch.cat(route, dim=-1).to(torch.int8) if spec.level > 1 else None,
        position=draw(0, 9, 2).short() if spec.level == 3 or spec.coordinates == "absolute" else None,
        central=torch.randn(*shape, central, generator=random) if central else None,
    )


def plain(values: Tensor) -> Any:
    """Numbers of Python, to compare with those that a test has written: `tolist` does not say its types."""
    return values.tolist()  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]


def observed(inputs: Inputs) -> Observation:
    """A scene [E, A, ...] as a controller hands it to a policy. It cannot be written on, as an episode in a file."""

    def array(field: Tensor) -> NDArray[Any]:
        values = field.numpy()
        values.flags.writeable = False
        return values

    return Observation(
        window=array(inputs.window).view(np.uint16),
        allowed=array(inputs.allowed),
        body=array(inputs.body),
        marks=array(inputs.marks),
        route=None if inputs.route is None else array(inputs.route),
        position=None if inputs.position is None else array(inputs.position),
    )


def score(policy: Policy, observation: Observation) -> NDArray[np.float32]:
    out = np.full((*observation.allowed.shape, len(Action)), np.nan, np.float32)
    policy.score(observation, out)
    return out


def useful(observation: Observation) -> NDArray[np.bool_]:
    """[E, A, 5]: the actions that would do something. A robot can always wait."""
    actions = np.arange(len(Action))
    return (observation.allowed[..., None] >> actions & 1 == 1) | (actions == Action.WAIT)


def play(  # noqa: PLR0913 - the last four have the value that nearly every test wants
    learner: Learner,
    inputs: Inputs,
    pay: Callable[[Tensor], Tensor],
    *,
    ended: Tensor | None = None,
    cut: Tensor | None = None,
    memory: Tensor | None = None,
    progress: float = 0.5,
) -> Sequences:
    """What a training loop would do in T steps, given the T + 1 scenes of `inputs`: the robots do not change them.

    `pay` says what each robot earns, [S, E, A], for the actions of a step.
    """
    seeds, steps, envs, robots = inputs.allowed.shape
    nothing = torch.zeros(seeds, steps - 1, envs, dtype=torch.bool)
    ended, cut = nothing if ended is None else ended, nothing if cut is None else cut
    start = memory = learner.initial_memory(envs, robots) if memory is None else memory
    decisions: list[Decision] = []
    for t in range(steps - 1):
        decision = learner.act(inputs.map(lambda field, t=t: field[:, t]), memory, progress)
        decisions.append(decision)
        over = (ended | cut)[:, t, :, None, None]
        memory = torch.where(over, learner.initial_memory(envs, robots), decision.memory)
    chosen = [decision.log_prob for decision in decisions if decision.log_prob is not None]
    return Sequences(
        inputs=inputs,
        action=torch.stack([decision.action for decision in decisions], dim=1),
        log_prob=torch.stack(chosen, dim=1) if chosen else None,
        reward=torch.stack([pay(decision.action).to(start.dtype) for decision in decisions], dim=1),
        ended=ended,
        cut=cut,
        memory=start,
    )
