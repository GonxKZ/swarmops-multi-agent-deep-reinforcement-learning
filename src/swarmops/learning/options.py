"""What can be chosen of each learner, and of a policy that plays. Nothing here needs PyTorch: the command line lists
the learners without it.

The defaults are those of the prototype that learned to deliver; `experiments/` writes down what each study uses.
"""

from typing import Annotated, Literal

from pydantic import Field

from swarmops.contracts.config import Seed, Strict

type Rate = Annotated[float, Field(gt=0, le=1)]
type Share = Annotated[float, Field(ge=0, le=1)]
type Count = Annotated[int, Field(ge=1, le=10_000)]
# One value for all the runs, or a list with that of each seed: that is how a tuning tries many at once.
type PerSeed[T] = T | Annotated[tuple[T, ...], Field(min_length=1)]


class Learning(Strict):
    """What the five have in common."""

    learning_rate: PerSeed[Rate] = 5e-4  # it never changes: the run of 20 million decisions is half of that of 40
    discount: Annotated[float, Field(ge=0, lt=1)] = 0.99
    hidden: Annotated[int, Field(ge=1, le=4096)] = 128  # numbers in each of the two layers
    memory: Annotated[int, Field(ge=0, le=4096)] = 0  # numbers that a robot remembers, with a GRU; 0, none
    span: Count = 20  # steps that the gradient goes back through the memory
    sharing: Literal["all", "none"] = "all"  # whether all the robots have the same weights, or each one its own
    messages: Literal["learned", "written"] | None = None  # at level 3: learned, if nobody says anything


class PolicyGradient(Learning):
    """`ippo` and `mappo`."""

    entropy: PerSeed[Annotated[float, Field(ge=0)]] = 0.01  # what it pays for not making up its mind too early
    clip: Rate = 0.2  # how far one update may move a probability
    gae_lambda: Share = 0.95  # 0 trusts the critic, and 1 what really happened
    epochs: Count = 4  # times that it goes over the same data
    minibatches: Count = 4  # parts, of whole warehouses, that it splits them into
    value_weight: Annotated[float, Field(ge=0)] = 0.5
    max_gradient: Annotated[float, Field(gt=0)] = 0.5  # length of the gradient of a seed


class ActionValue(Learning):
    """`idqn`, `vdn` and `qmix`."""

    exploration: PerSeed[Share] = 0.05  # how often it ends up doing something other than what seems best
    exploration_decay: PerSeed[Rate] = 0.5  # part of the training that it takes to get there, from trying everything
    target_rate: Rate = 0.01  # how much of the learned network goes into the one that sets the targets, per update
    max_gradient: Annotated[float, Field(gt=0)] = 10.0


class Channel(Strict):
    """What happens to the messages on their way. It is for finding out if a trained network uses them.

    The draws depend on the batch, because a policy does not know which warehouse it is in.
    """

    # shuffled: each robot sends the message of another of its warehouse, which changes in each step.
    content: Literal["sent", "silent", "shuffled"] = "sent"
    lost: Annotated[float, Field(ge=0, le=1)] = 0.0  # how often nobody hears a message
    seed: Seed = 0

    @property
    def perfect(self) -> bool:
        """Whether every message arrives as it was sent."""
        return self.content == "sent" and not self.lost


def each_seed(options: Learning, name: str, seeds: int) -> list[float]:
    """The value of an option for each run."""
    value: float | tuple[float, ...] = getattr(options, name)
    if not isinstance(value, tuple):
        return [value] * seeds
    if len(value) != seeds:
        raise ValueError(f"`{name}` has {len(value)} values and there are {seeds} seeds: it takes one, or one for each")
    return list(value)
