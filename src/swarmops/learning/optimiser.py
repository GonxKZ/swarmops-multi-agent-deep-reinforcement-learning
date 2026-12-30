"""Adam for many runs whose weights are in the same tensors.

`torch.optim.Adam` has one learning rate for a whole tensor, and `clip_grad_norm_` one norm for all of them: a seed with
large gradients would slow the others down. Here each seed has its own of both.
"""

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Final

import torch
from torch import Tensor, nn

_MEAN: Final = 0.9  # how much of the average of the gradients is kept in each step
_SQUARE: Final = 0.999  # and of the average of their squares
_EPSILON: Final = 1e-5  # larger than the 1e-8 of PyTorch, as usual with PPO: it calms the steps of tiny gradients


class Optimiser:
    def __init__(self, parameters: Iterable[nn.Parameter], rates: Sequence[float], limit: float) -> None:
        """The first dimension of a parameter is the seed, or the seed and the robot, in that order."""
        self._parameters = list(parameters)
        self._seeds, self._limit, self._steps = len(rates), limit, 0
        self._rates = [self._spread(torch.tensor(rates, dtype=p.dtype, device=p.device), p) for p in self._parameters]
        self._means = [torch.zeros_like(parameter) for parameter in self._parameters]
        self._squares = [torch.zeros_like(parameter) for parameter in self._parameters]

    def step(self) -> Tensor:
        """Use up the gradients. It returns how long that of each seed was, before shortening it."""
        norms = self.clip()
        self._steps += 1
        mean_so_far, square_so_far = 1 - _MEAN**self._steps, 1 - _SQUARE**self._steps  # both averages began at zero
        with torch.no_grad():
            for weight, rate, mean, square in zip(
                self._parameters, self._rates, self._means, self._squares, strict=True
            ):
                gradient = self._gradient(weight)
                mean.lerp_(gradient, 1 - _MEAN)
                square.mul_(_SQUARE).addcmul_(gradient, gradient, value=1 - _SQUARE)
                size = (square.sqrt() / square_so_far**0.5).add_(_EPSILON)
                weight.addcdiv_(rate * mean, size, value=-1 / mean_so_far)
                weight.grad = None
        return norms

    def clip(self) -> Tensor:
        """Shorten the gradient of the seeds that go over the limit. It returns the length that each one had, [S]."""
        squares = [self._gradient(p).reshape(self._seeds, -1).square().sum(1) for p in self._parameters]
        norms = torch.stack(squares).sum(0).sqrt()
        factors = (self._limit / (norms + 1e-6)).clamp(max=1)
        for parameter in self._parameters:
            self._gradient(parameter).mul_(self._spread(factors, parameter))
        return norms

    def state_dict(self) -> dict[str, Any]:
        return {"steps": self._steps, "means": self._means, "squares": self._squares}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self._steps = int(state["steps"])
        for name, mine in (("means", self._means), ("squares", self._squares)):
            for tensor, saved in zip(mine, state[name], strict=True):
                tensor.copy_(saved)

    def _spread(self, each: Tensor, parameter: Tensor) -> Tensor:
        """One number per seed, with the shape that multiplies a parameter."""
        return each.repeat_interleave(len(parameter) // self._seeds).view(-1, *[1] * (parameter.dim() - 1))

    @staticmethod
    def _gradient(parameter: nn.Parameter) -> Tensor:
        if parameter.grad is None:
            raise ValueError("there is a weight that the loss does not depend on")
        return parameter.grad
