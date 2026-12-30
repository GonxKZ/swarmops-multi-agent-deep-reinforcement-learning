"""What a robot may know, and what it may do with it."""

from dataclasses import replace
from typing import Any

import pytest
import torch
from learning.scenes import plain, scene
from torch import Tensor

from swarmops.contracts.control import ObservationSpec
from swarmops.contracts.grid import Action
from swarmops.learning.actor import Actor, explore
from swarmops.learning.networks import initialise
from swarmops.learning.types import Inputs, Network

pytestmark = pytest.mark.usefixtures("double")

LOCAL, GOAL, MESSAGES = (ObservationSpec(level=level) for level in (1, 2, 3))
SHARED = {
    "local": Network(spec=LOCAL, hidden=16),
    "goal": Network(spec=GOAL, hidden=16),
    "memory": Network(spec=GOAL, hidden=16, memory=8),
    "learned messages": Network(spec=MESSAGES, hidden=16, messages="learned"),
    "written messages": Network(spec=MESSAGES, hidden=16, messages="written"),
    "messages and memory": Network(spec=MESSAGES, hidden=16, memory=8, messages="learned"),
}
APART = {
    "each its own": Network(spec=GOAL, hidden=16, robots=4),
    "each its own, with everything": Network(spec=MESSAGES, hidden=16, robots=4, memory=8, messages="learned"),
}
RUNS, STEPS, ENVS, ROBOTS = 2, 6, 3, 4

every_network = pytest.mark.parametrize("network", [*SHARED.values(), *APART.values()], ids=[*SHARED, *APART])
every_shared_network = pytest.mark.parametrize("network", SHARED.values(), ids=SHARED)


def build(network: Network) -> Actor:
    actor = Actor(network, RUNS)
    initialise(actor, [torch.Generator().manual_seed(seed) for seed in range(RUNS)])
    return actor


def play(actor: Actor, inputs: Inputs, restart: Tensor | None = None) -> Tensor:
    envs, robots = inputs.allowed.shape[2:]
    kept = torch.zeros(RUNS, envs, robots, actor.keeps)
    return actor(inputs, kept, torch.zeros(inputs.allowed.shape[:3], dtype=torch.bool) if restart is None else restart)[
        0
    ]


def watch(network: Network, *, central: int = 0) -> Inputs:
    return scene(network.spec, RUNS, STEPS, ENVS, ROBOTS, central=central)


@every_network
def test_only_what_would_do_something_has_a_score(network: Network) -> None:
    inputs = watch(network)
    scores = play(build(network), inputs)
    for action in Action:
        useful = inputs.allowed >> action & 1 == 1
        expected = torch.ones_like(useful) if action is Action.WAIT else useful  # a robot can always wait
        assert torch.equal(scores[..., action].isfinite(), expected)
    assert not scores.isnan().any()


@every_network
def test_the_robots_never_read_what_only_the_critic_may(network: Network) -> None:
    inputs, actor = watch(network, central=5), build(network)
    assert inputs.central is not None
    scores = play(actor, inputs)
    for central in (inputs.central + 1, None):
        assert torch.equal(play(actor, replace(inputs, central=central)), scores)


def tell_others(inputs: Inputs, step: int, robot: int) -> Inputs:
    """The same scene, but at one step a robot knows something else. Where it is does not change."""
    other = scene(ObservationSpec(level=3), RUNS, STEPS, ENVS, ROBOTS, seed=99)

    def swap(mine: Tensor, its: Tensor) -> Tensor:
        changed = mine.clone()
        changed[:, step, :, robot] = its[:, step, :, robot]
        return changed

    return replace(
        inputs,
        **{
            name: swap(getattr(inputs, name), getattr(other, name))
            for name in ("window", "allowed", "body", "marks", "route")
            if getattr(inputs, name) is not None
        },
    )


@every_network
def test_what_another_robot_knows_only_arrives_in_a_message(network: Network) -> None:
    inputs, actor = watch(network), build(network)
    if inputs.position is not None:
        inputs.position[..., 1, :] = inputs.position[..., 0, :]  # robots 0 and 1 are always near
        inputs.position[..., 2, :] = 100  # and robot 2, far away
    before, after = play(actor, inputs), play(actor, tell_others(inputs, step=2, robot=1))
    changed = (before != after).flatten(-1).any(-1).transpose(0, 1).flatten(1, 2).any(1)  # [STEPS, ROBOTS]
    assert plain(changed[2]) == [False, True, False, False]
    heard = network.messages is not None
    assert changed[3, 0] == heard  # one step later, and only at level 3
    assert not changed[:2].any()
    assert not changed[:, 2].any()


@every_shared_network
def test_the_order_of_the_robots_is_the_order_of_the_scores(network: Network) -> None:
    inputs, actor, order = watch(network), build(network), torch.tensor([2, 0, 3, 1])
    moved = play(actor, inputs.map(lambda field: field[:, :, :, order]))
    torch.testing.assert_close(moved, play(actor, inputs)[:, :, :, order])


@pytest.mark.parametrize("name", ["learned messages", "written messages", "messages and memory"])
def test_moving_the_whole_map_changes_no_score(name: str) -> None:
    inputs, actor = watch(SHARED[name]), build(SHARED[name])
    assert inputs.position is not None
    moved = replace(inputs, position=inputs.position + torch.tensor([31, -7], dtype=torch.int16))
    assert torch.equal(play(actor, moved), play(actor, inputs))


@every_network
def test_a_warehouse_does_not_change_another(network: Network) -> None:
    inputs, actor = watch(network), build(network)
    other = scene(network.spec, RUNS, STEPS, ENVS, ROBOTS, seed=99)

    def swap(mine: Tensor, its: Tensor) -> Tensor:
        return torch.cat([mine[:, :, :1], its[:, :, 1:]], dim=2)

    fields: dict[str, Any] = {
        name: None if (mine := getattr(inputs, name)) is None else swap(mine, getattr(other, name))
        for name in Inputs.__slots__
    }
    before, after = play(actor, inputs), play(actor, Inputs(**fields))
    assert torch.equal(before[:, :, 0], after[:, :, 0])
    assert not torch.equal(before[:, :, 1:], after[:, :, 1:])


@every_network
def test_a_whole_sequence_gives_the_same_as_step_by_step(network: Network) -> None:
    inputs, actor = watch(network), build(network)
    restart = torch.zeros(RUNS, STEPS, ENVS, dtype=torch.bool)
    restart[:, 3, 1] = True
    whole = play(actor, inputs, restart)
    kept = torch.zeros(RUNS, ENVS, ROBOTS, actor.keeps)
    for t in range(STEPS):
        kept = kept * torch.logical_not(restart[:, t, :, None, None])
        scores, kept = actor.step(inputs.map(lambda field, t=t: field[:, t]), kept)
        torch.testing.assert_close(scores, whole[:, t])


def test_robots_that_do_not_share_weights_decide_in_their_own_way() -> None:
    alike = scene(GOAL, RUNS, STEPS, ENVS, 1).map(lambda field: field.expand(-1, -1, -1, 4, *field.shape[4:]))
    for name, same in (("goal", True), ("each its own", False)):
        network = {**SHARED, **APART}[name]
        scores = play(build(network), alike)
        assert torch.equal(scores[..., 0, :], scores[..., 1, :]) == same


@pytest.mark.parametrize("coordinates", ["relative", "absolute"])
@pytest.mark.parametrize("level", [1, 2])
def test_a_network_without_memory_has_less_than_40_000_weights(level: int, coordinates: str) -> None:
    spec = ObservationSpec.model_validate({"level": level, "coordinates": coordinates})
    assert sum(weight.numel() for weight in Actor(Network(spec=spec), runs=1).parameters()) < 40_000


def test_exploring_is_nearly_always_the_best_action_and_the_others_in_equal_shares() -> None:
    never = float("-inf")
    values = torch.tensor(
        [[1.0, 5.0, never, 2.0, 0.0], [3.0, never, never, never, never], [1.0, 1.5, never, never, 0.0]]
    )
    shares = explore(values, torch.tensor(0.06)).exp()
    torch.testing.assert_close(
        shares, torch.tensor([[0.02, 0.94, 0, 0.02, 0.02], [1, 0, 0, 0, 0], [0.03, 0.94, 0, 0, 0.03]])
    )
    # With nothing learned yet, every useful action is as likely as the best one.
    torch.testing.assert_close(explore(values, torch.tensor(1.0)).exp()[0], torch.tensor([0.25, 0.25, 0, 0.25, 0.25]))
