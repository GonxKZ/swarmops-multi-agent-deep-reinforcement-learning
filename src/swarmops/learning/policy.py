"""A trained network that moves robots, and the two files that hold it.

`model.safetensors` has the weights: a format that only stores numbers, so opening the file of a stranger cannot run
anything. `model.json` says what network they are for and where they come from.
"""

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final, cast

import numpy as np
import torch
from numpy.typing import NDArray
from pydantic import PositiveInt
from safetensors import SafetensorError, deserialize  # pyright: ignore[reportUnknownVariableType] - it has no types
from safetensors.torch import load, save
from torch import Tensor

from swarmops.contracts.config import Strict
from swarmops.contracts.control import Observation, ObservationSpec, Weights
from swarmops.learning.actor import Actor, explore
from swarmops.learning.options import Channel
from swarmops.learning.types import Inputs, Network

_WEIGHTS: Final = "model.safetensors"
_MODEL: Final = "model.json"
_TEXT_LIMIT: Final = 64 * 1024  # bytes of `model.json`, and of the names and shapes that begin the other file
_STEP: Final = 2.0**-20  # that of the numbers of a policy: a millionth of a log-probability changes no decision


class Model(Strict):
    """What `model.json` says."""

    network: Network
    parameters: PositiveInt  # how many weights there are, those of all the robots if they do not share them
    weights: Weights


class NetworkPolicy:
    """The same observations give the same scores, bit by bit, with any batch, number of threads or processor.

    How a product of matrices is split changes its last digits. So it computes in double precision, on the CPU, and
    after each step it rounds the scores and what the robots remember: what the split changes gets lost there, and
    cannot grow from step to step.
    """

    def __init__(
        self,
        network: Network,
        tensors: Mapping[str, Tensor],
        *,
        channel: Channel | None = None,
        weights: Weights | None = None,
    ) -> None:
        """`tensors` are those that `Learner.actor` gives, and `weights` says which file they were read from."""
        self._network, self._weights = network, weights
        self._channel = channel or Channel()
        if network.messages is None and not self._channel.perfect:
            raise ValueError("this policy sends no messages: there is nothing to silence, to shuffle or to lose")
        self._actor = Actor(network, runs=1).double().requires_grad_(requires_grad=False)
        self._actor.load_state_dict({name: _as_stored(network, tensor) for name, tensor in tensors.items()})
        self._kept = self._nothing(0, 0)
        self._random = torch.Generator()

    @property
    def spec(self) -> ObservationSpec:
        return self._network.spec

    @property
    def weights(self) -> Weights | None:
        return self._weights

    def reset(self, envs: int, robots: int, mask: NDArray[np.bool_] | None = None) -> None:
        if self._network.robots not in (None, robots):
            raise ValueError(f"these weights are of {self._network.robots} robots, one by one, and there are {robots}")
        if mask is None:
            self._kept = self._nothing(envs, robots)
            self._random.manual_seed(self._channel.seed)
        elif self._kept.shape[1:3] == (envs, robots):
            self._kept[:, torch.tensor(mask)] = 0
        else:
            raise ValueError(f"the first `reset` of {envs} warehouses with {robots} robots cannot leave any out")

    def score(self, observation: Observation, out: NDArray[np.float32]) -> None:
        if observation.allowed.shape != self._kept.shape[1:3]:
            raise ValueError(
                f"`reset` prepared {self._kept.shape[1:3]} robots, and here are {observation.allowed.shape}"
            )
        values, kept = self._actor.step(_tensors(observation), self._delivered(self._kept))
        share = self._network.exploration
        scores = values.log_softmax(dim=-1) if share is None else explore(values, values.new_tensor(share))
        out[...], self._kept = _rounded(scores)[0].numpy(), _rounded(kept)

    def _nothing(self, envs: int, robots: int) -> Tensor:
        """What the robots keep before they have seen anything."""
        return torch.zeros(1, envs, robots, self._actor.keeps, dtype=torch.float64)

    def _delivered(self, kept: Tensor) -> Tensor:
        """What the robots keep, with the messages as they arrive."""
        channel, own = self._channel, self._network.memory
        if channel.perfect:
            return kept
        memory, voice = kept[..., :own], kept[..., own:]
        _, envs, robots, _ = voice.shape
        if channel.content == "silent":
            voice = torch.zeros_like(voice)
        elif channel.content == "shuffled":
            # Nobody keeps its own, as could happen with any order: of two robots, half of the times.
            steps = torch.randint(1, max(robots, 2), (1, envs, 1), generator=self._random)
            speaker = (torch.arange(robots) + steps) % robots
            voice = voice.gather(-2, speaker.unsqueeze(-1).expand_as(voice))
        arrives = torch.rand((1, envs, robots, 1), generator=self._random) >= channel.lost
        return torch.cat([memory, voice * arrives], dim=-1)


def save_policy(  # noqa: PLR0913 - the last four are what `Weights` says of where they come from
    folder: Path,
    network: Network,
    tensors: Mapping[str, Tensor],
    *,
    run: str,
    training_seed: int,
    decisions: int,
    commit: str,
) -> Weights:
    """Write both files. `network` and `tensors` are those that `Learner.network` and `Learner.actor` give."""
    folder.mkdir(parents=True, exist_ok=True)
    data = save({name: tensor.cpu().contiguous() for name, tensor in tensors.items()})
    weights = Weights(
        sha256=hashlib.sha256(data).hexdigest(),
        run=run,
        training_seed=training_seed,
        decisions=decisions,
        commit=commit,
    )
    model = Model(network=network, parameters=sum(tensor.numel() for tensor in tensors.values()), weights=weights)
    (folder / _WEIGHTS).write_bytes(data)
    # Last: if the program stops in between, the digest does not match and nobody plays with half a file.
    (folder / _MODEL).write_text(model.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return weights


def load_policy(folder: Path, channel: Channel | None = None) -> NetworkPolicy:
    """Read both files. Anything that does not fit is a ValueError that says what: they may come from anywhere."""
    model = Model.model_validate_json(_read(folder / _MODEL, _TEXT_LIMIT))
    with torch.device("meta"):  # only names and shapes: no memory is taken for a network that may not be there
        shapes = {
            name: weight.shape[1:] if model.network.robots in (None, 1) else weight.shape
            for name, weight in Actor(model.network, runs=1).named_parameters()
        }
    path, count = folder / _WEIGHTS, sum(shape.numel() for shape in shapes.values())
    if model.parameters != count:
        raise ValueError(f"{folder / _MODEL} counts {model.parameters} weights, and its network has {count}")
    data = _read(path, 4 * count + _TEXT_LIMIT)
    if hashlib.sha256(data).hexdigest() != model.weights.sha256:
        raise ValueError(f"{path} is not the file that {_MODEL} talks about: its SHA-256 is another one")
    _compare(path, data, shapes)
    tensors = load(data)
    if not all(tensor.isfinite().all() for tensor in tensors.values()):
        raise ValueError(f"{path} has weights that are not finite numbers")
    return NetworkPolicy(model.network, tensors, channel=channel, weights=model.weights)


def _read(path: Path, limit: int) -> bytes:
    """The whole file, unless it is larger than it can be."""
    size = path.stat().st_size
    if size > limit:
        raise ValueError(f"{path} has {size} bytes, and it cannot have more than {limit}")
    with path.open("rb") as file:
        return file.read(size)


def _compare(path: Path, data: bytes, shapes: Mapping[str, torch.Size]) -> None:
    """The names, types and sizes that the file declares, before making a tensor with any of them."""
    try:
        views = cast("list[tuple[str, dict[str, Any]]]", deserialize(data))
    except SafetensorError as error:
        raise ValueError(f"{path} is not a safetensors file: {error}") from error
    found = {name: f"{view['dtype']} {view['shape']}" for name, view in views}
    expected = {name: f"F32 {list(shape)}" for name, shape in shapes.items()}
    for name in sorted(expected.keys() | found.keys()):
        there, right = found.get(name, "missing"), expected.get(name, "nothing")
        if there != right:
            raise ValueError(f"{path} does not have the network of {_MODEL}: {name!r} is {there}, instead of {right}")


def _rounded(numbers: Tensor) -> Tensor:
    """To a fixed step, and not to so many digits: those of a number next to zero would still be in doubt."""
    return (numbers / _STEP).round() * _STEP + 0.0  # adding zero leaves a single one, without -0.0


def _as_stored(network: Network, tensor: Tensor) -> Tensor:
    """With the dimension of the groups, that `Learner.actor` takes away when the robots share their weights."""
    return tensor.unsqueeze(0) if network.robots in (None, 1) else tensor


def _tensors(observation: Observation) -> Inputs:
    """A copy, as if there were a single seed. Nothing here ever learns `central`."""

    def copied(values: NDArray[np.integer]) -> Tensor:
        return torch.tensor(values).unsqueeze(0)

    return Inputs(
        window=copied(observation.window.view(np.int16)),
        allowed=copied(observation.allowed),
        body=copied(observation.body),
        marks=copied(observation.marks),
        route=None if observation.route is None else copied(observation.route),
        position=None if observation.position is None else copied(observation.position),
        central=None,
    )
