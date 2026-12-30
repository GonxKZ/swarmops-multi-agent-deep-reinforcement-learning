"""What to aim at: advantages, targets and their scale. Pure functions of tensors [S, T, ...], with nothing averaged
over the seeds.

`ended` means that nothing comes after that step. `cut` means that the clock stopped the episode there: what follows
keeps its value, but the next step of the data belongs to another episode.
"""

from collections.abc import Mapping
from typing import Any, Final

import torch
from torch import Tensor

_LEAST_DEVIATION: Final = 0.1  # of the returns, as in the code of MAPPO: rewards that never change would divide by zero


def advantage(  # noqa: PLR0913 - one for each letter of the formula
    reward: Tensor, value: Tensor, following: Tensor, ended: Tensor, cut: Tensor, *, discount: float, gae_lambda: float
) -> Tensor:
    """How much better each step went than expected, looking less and less at the steps that come after it.

    `following` is the value of what was seen after each step: at a cut, of the last thing seen before the reset.
    """
    alive = torch.logical_not(ended)
    surprise = reward + discount * alive * following - value
    linked = discount * gae_lambda * torch.logical_not(ended | cut)
    out = [surprise[:, -1]]
    for t in reversed(range(reward.shape[1] - 1)):
        out.append(surprise[:, t] + linked[:, t] * out[-1])
    return torch.stack(out[::-1], dim=1)


def surrogate(ratio: Tensor, advantage: Tensor, clip: float) -> Tensor:
    """The objective of PPO: there is nothing to gain by moving a probability further than `clip` in one update."""
    return torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)


def preferred(online: Tensor, target: Tensor) -> Tensor:
    """What the target network [..., actions] thinks of the action that the online network prefers.

    A single network that chose and valued would believe its own mistakes, because the largest is always chosen.
    """
    return target.gather(-1, online.argmax(-1, keepdim=True)).squeeze(-1)


def one_step(reward: Tensor, following: Tensor, ended: Tensor, *, discount: float) -> Tensor:
    return reward + discount * torch.logical_not(ended) * following


def standardise(values: Tensor) -> Tensor:
    """Mean 0 and deviation 1 in each seed."""
    around = tuple(range(1, values.dim()))
    deviation, mean = torch.std_mean(values, dim=around, correction=0, keepdim=True)
    return (values - mean) / (deviation + 1e-8)


class Scale:
    """Mean and deviation of all the returns that each seed has seen. The critic learns numbers close to one, whatever
    the reward is worth, and `restore` gives them back their size."""

    def __init__(self, seeds: int, device: torch.device) -> None:
        # Double precision: after millions of returns, a new one would not change a mean of 32 bits.
        self._count = 0
        self._mean = torch.zeros(seeds, dtype=torch.float64, device=device)
        self._squares = torch.zeros(seeds, dtype=torch.float64, device=device)  # of the distances to the mean, added up

    def update(self, returns: Tensor) -> None:
        batch = returns.detach().flatten(1).double()
        variance, mean = torch.var_mean(batch, dim=1, correction=0)
        before, new = self._count, batch.shape[1]
        self._count += new
        jump = mean - self._mean
        self._mean = self._mean + jump * new / self._count
        self._squares = self._squares + variance * new + jump.square() * before * new / self._count

    def normalise(self, returns: Tensor) -> Tensor:
        mean, deviation = self._moments(returns)
        return (returns - mean) / deviation

    def restore(self, values: Tensor) -> Tensor:
        mean, deviation = self._moments(values)
        return values * deviation + mean

    def state_dict(self) -> dict[str, Any]:
        return {"count": self._count, "mean": self._mean, "squares": self._squares}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self._count = int(state["count"])
        self._mean, self._squares = (state[name].to(self._mean) for name in ("mean", "squares"))

    def _moments(self, like: Tensor) -> tuple[Tensor, Tensor]:
        if self._count:
            deviation = (self._squares / self._count).sqrt().clamp(min=_LEAST_DEVIATION)
        else:
            deviation = torch.ones_like(self._mean)
        shape = (-1, *[1] * (like.dim() - 1))
        return self._mean.to(like.dtype).view(shape), deviation.to(like.dtype).view(shape)
