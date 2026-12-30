"""What only PPO does: pay for keeping the options open, and use a critic, which may see the whole warehouse."""

from dataclasses import replace

import pytest
import torch
from learning.scenes import plain, play, scene
from pydantic import JsonValue
from torch import Tensor

from swarmops.contracts.config import Component
from swarmops.contracts.control import BODY, ObservationSpec
from swarmops.contracts.grid import Action
from swarmops.learning.learners import LEARNERS
from swarmops.learning.networks import initialise
from swarmops.learning.options import PolicyGradient
from swarmops.learning.ppo import Critic
from swarmops.learning.types import Inputs, Learner, Shape

GOAL, CENTRAL = ObservationSpec(level=2), 4
# One step of the optimiser each time that it goes over the data, and few of them: enough to learn something easy.
FAST: dict[str, JsonValue] = {"learning_rate": 0.02, "epochs": 2, "minibatches": 1}


def shape(*seeds: int) -> Shape:
    return Shape(seeds=seeds, spec=GOAL, central=CENTRAL, robots=3)


def build(name: str, *seeds: int, **options: JsonValue) -> Learner:
    return LEARNERS.build(Component(name=name, options={"hidden": 16, **options}))(shape(*seeds), torch.device("cpu"))


def test_paying_for_entropy_keeps_the_options_open() -> None:
    learner = build("ippo", 0, 0, entropy=[0.0, 1.0], discount=0.0, **FAST)
    entropy: list[Tensor] = []
    for step in range(30):
        seen = scene(GOAL, 1, 2, 32, 3, seed=step).map(lambda field: field.expand(2, *field.shape[1:]))
        data = play(learner, seen, lambda action: (action == Action.FORWARD).float())
        entropy.append(learner.learn(data)["entropy"])
    decided, undecided = plain(entropy[-1])
    assert decided < 0.3 * undecided


@pytest.mark.parametrize("name", ["ippo", "mappo"])
def test_the_critic_learns_to_foresee_what_the_robots_are_paid(name: str) -> None:
    learner = build(name, 0, 1, discount=0.0, **FAST)
    explained: list[Tensor] = []
    for step in range(60):
        seen = scene(GOAL, 2, 2, 32, 3, central=CENTRAL, seed=step)
        loaded = seen.body[:, 0, ..., BODY.index("loaded")].float()
        explained.append(learner.learn(play(learner, seen, lambda _, pay=loaded: pay))["explained_variance"])
    assert explained[0].max() < 0.5
    assert explained[-1].min() > 0.9


def test_a_critic_that_doubts_when_all_are_paid_the_same_is_as_bad_as_it_gets() -> None:
    learner = build("ippo", 0, discount=0.0)
    data = play(learner, scene(GOAL, 1, 3, 8, 3), lambda action: torch.ones(action.shape))
    assert plain(learner.learn(data)["explained_variance"]) == [-1.0]


def critic(*, central: bool) -> Critic:
    network = Critic(1, shape(0), PolicyGradient(hidden=16), central=central)
    initialise(network, [torch.Generator().manual_seed(0)])
    return network


def value(critic: Critic, inputs: Inputs) -> Tensor:
    """[T, E, A]"""
    nothing = torch.zeros(1, *inputs.allowed.shape[2:], 0)
    return critic(inputs, nothing, torch.zeros(inputs.allowed.shape[:3], dtype=torch.bool))[0][0]


def change_the_last_robot(field: Tensor) -> Tensor:
    changed = field.clone()
    changed[..., 2, :] = field.flip(1)[..., 2, :]  # as it was in the other step
    return changed


@pytest.mark.usefixtures("double")
def test_the_critic_of_ippo_only_knows_what_its_robot_does() -> None:
    network, seen = critic(central=False), scene(GOAL, 1, 2, 5, 3, central=CENTRAL)
    before = value(network, seen)
    assert torch.equal(value(network, replace(seen, central=None)), before)
    after = value(network, replace(seen, body=change_the_last_robot(seen.body)))
    assert torch.equal(after[..., :2], before[..., :2])
    assert not torch.equal(after[..., 2], before[..., 2])


@pytest.mark.usefixtures("double")
def test_the_critic_of_mappo_values_a_robot_by_all_that_surrounds_it() -> None:
    network, seen = critic(central=True), scene(GOAL, 1, 2, 5, 3, central=CENTRAL)
    before = value(network, seen)
    assert seen.central is not None
    for changed in (
        replace(seen, body=change_the_last_robot(seen.body)),
        replace(seen, central=change_the_last_robot(seen.central)),
    ):
        after = value(network, changed)
        assert (after != before).flatten(0, 1).any(0).all()
    order = torch.tensor([2, 0, 1])
    torch.testing.assert_close(value(network, seen.map(lambda field: field[:, :, :, order])), before[..., order])


@pytest.mark.usefixtures("double")
@pytest.mark.parametrize("name", ["ippo", "mappo"])
def test_the_critic_goes_on_with_what_it_remembered_while_the_robots_acted(name: str) -> None:
    """Six steps in one go are valued like the first three and then the other three."""

    def learn(first: int, last: int) -> float:
        """What the robots are worth, on average, in some steps of an episode that began at step 0."""
        learner = build(name, 0, memory=8)  # always with the same weights
        memory = learner.initial_memory(5, 3)
        for t in range(first):
            memory = learner.act(seen.map(lambda field, t=t: field[:, t]), memory, 0).memory
        part = seen.map(lambda field: field[:, first : last + 1])
        return learner.learn(play(learner, part, torch.zeros_like, memory=memory))["value"].item()

    seen = scene(GOAL, 1, 7, 5, 3, central=CENTRAL)
    assert learn(0, 6) == pytest.approx((learn(0, 3) + learn(3, 6)) / 2)
