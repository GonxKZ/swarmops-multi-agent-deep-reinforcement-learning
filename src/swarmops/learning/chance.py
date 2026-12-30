"""The random numbers of each run, which do not depend on the runs that learn beside it."""

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor


class Chance:
    def __init__(self, seeds: Sequence[int], device: torch.device) -> None:
        self._device = device
        self._generators = [torch.Generator(device).manual_seed(seed) for seed in seeds]

    def choose(self, log_probs: Tensor) -> Tensor:
        """Draw an action for each row of [S, ..., actions]. One with minus infinity never comes out."""
        shape, kind = log_probs.shape[1:], log_probs.dtype
        uniform = torch.stack(
            [torch.rand(shape, generator=g, device=self._device, dtype=kind) for g in self._generators]
        )
        # Whoever is largest after adding this noise is a fair draw, and there is no need to add probabilities up. A
        # zero would be a noise of minus infinity, and then an action that can be done would look like one that cannot.
        noise = -torch.log(-torch.log(uniform.clamp(min=torch.finfo(kind).tiny)))
        return (log_probs + noise).argmax(dim=-1)

    def orders(self, count: int) -> Tensor:
        """[S, count]: the numbers below `count`, shuffled for each run."""
        return torch.stack([torch.randperm(count, generator=g, device=self._device) for g in self._generators])

    def state_dict(self) -> dict[str, Any]:
        return {"generators": [generator.get_state() for generator in self._generators]}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        for generator, saved in zip(self._generators, state["generators"], strict=True):
            generator.set_state(saved.cpu())  # wherever the file was loaded
