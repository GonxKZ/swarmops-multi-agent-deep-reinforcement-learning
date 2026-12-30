"""How the steps of a sequence are cut into episodes, and how what the robots did is played again to learn from it."""

import pytest
import torch
from learning.scenes import plain, play, scene
from torch import Tensor

from swarmops.contracts.config import Component
from swarmops.contracts.control import ObservationSpec
from swarmops.contracts.grid import Action
from swarmops.learning.chance import Chance
from swarmops.learning.learners import LEARNERS
from swarmops.learning.runs import restarts
from swarmops.learning.types import Learner, Sequences, Shape

GOAL, MESSAGES = ObservationSpec(level=2), ObservationSpec(level=3)


def build(name: str, spec: ObservationSpec, **options: float) -> Learner:
    factory = LEARNERS.build(Component(name=name, options={"hidden": 16, **options}))
    return factory(Shape(seeds=(0, 1), spec=spec, central=4, robots=3), torch.device("cpu"))


def forward(action: Tensor) -> Tensor:
    return (action == Action.FORWARD).double()


def flags(*steps: int, of: int = 6) -> Tensor:
    """[2, steps, 2]: true at some steps of the first warehouse."""
    marked = torch.zeros(2, of, 2, dtype=torch.bool)
    marked[:, list(steps), 0] = True
    return marked


def sequences(ended: Tensor, cut: Tensor) -> Sequences:
    return play(build("ippo", GOAL), scene(GOAL, 2, 7, 2, 3), forward, ended=ended, cut=cut)


def test_the_memory_begins_again_after_an_end_but_not_for_the_last_thing_seen() -> None:
    restart = restarts(sequences(ended=flags(2), cut=flags(5)))
    assert plain(restart[0, :, 0]) == [False, False, False, True, False, False, False]  # step 6 is of the same episode
    assert not restart[:, :, 1].any()


def test_a_cut_inside_a_sequence_is_refused() -> None:
    with pytest.raises(ValueError, match="cut inside a sequence"):
        restarts(sequences(ended=flags(), cut=flags(3)))


@pytest.mark.usefixtures("double")
@pytest.mark.parametrize("name", ["ippo", "mappo"])
@pytest.mark.parametrize("spec", [GOAL, MESSAGES], ids=["goal", "messages"])
@pytest.mark.parametrize("memory", [0, 8])
def test_learning_goes_over_exactly_what_was_decided(name: str, spec: ObservationSpec, memory: int) -> None:
    """If the memory or the messages were not those of the moment, the policy would seem to have changed already."""
    learner = build(name, spec, memory=memory, epochs=1, minibatches=1)
    for _ in range(2):  # the second time, with weights that have already learned something
        data = play(learner, scene(spec, 2, 7, 2, 3, central=4), forward, ended=flags(2), cut=flags(5))
        figures = learner.learn(data)
        assert figures["divergence"].abs().max() < 1e-12
        assert not figures["clipped"].any()


@pytest.mark.usefixtures("double")
def test_what_was_seen_last_is_valued_with_the_memory_of_its_episode() -> None:
    """Nobody is paid, so the returns are the values of what comes next: a cut at the end must not change them."""
    returned: list[Tensor] = []
    for cut in (flags(), flags(5)):
        learner = build("ippo", GOAL, memory=8, gae_lambda=0.0, minibatches=1)
        data = play(learner, scene(GOAL, 2, 7, 2, 3), lambda action: torch.zeros(action.shape), cut=cut)
        returned.append(learner.learn(data)["return"])
    assert returned[0].all()
    assert torch.equal(returned[0], returned[1])


def test_the_draws_follow_the_probabilities_and_never_give_what_is_impossible() -> None:
    chance = Chance([3, 4], torch.device("cpu"))
    shares = torch.tensor([0.5, 0.0, 0.2, 0.3, 0.0])
    drawn = chance.choose(shares.log().expand(2, 50_000, 5))
    for seed in range(2):
        found = torch.bincount(drawn[seed], minlength=5) / 50_000
        assert (found[shares == 0] == 0).all()
        assert (found - shares).abs().max() < 0.01  # more than four times the deviation of the mean
    assert not torch.equal(drawn[0], drawn[1])


def test_what_is_impossible_does_not_come_out_even_if_the_generator_gives_a_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One in sixteen million numbers of 32 bits is exactly zero, and a training draws many more."""

    def zeros(shape: tuple[int, ...], **_: object) -> Tensor:
        return torch.zeros(shape)

    monkeypatch.setattr(torch, "rand", zeros)
    scores = torch.tensor([[[-torch.inf, 0.0, -torch.inf]]])
    assert plain(Chance([0], torch.device("cpu")).choose(scores)) == [[1]]


def test_every_seed_shuffles_on_its_own() -> None:
    order = Chance([3, 4], torch.device("cpu")).orders(100)
    assert plain(order.sort(dim=1).values) == [list(range(100))] * 2
    assert not torch.equal(order[0], order[1])
    assert torch.equal(order[1], Chance([4], torch.device("cpu")).orders(100)[0])
