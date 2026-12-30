"""A policy that plays, and its two files: the same scores after reading them back, and nothing run on the way."""

import hashlib
import json
import pickletools
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from learning.scenes import observed, scene, score, useful
from numpy.typing import NDArray
from pydantic import ValidationError
from safetensors.torch import load, save
from torch import Tensor

from swarmops.contracts.control import Observation, ObservationSpec
from swarmops.learning.actor import Actor
from swarmops.learning.networks import initialise
from swarmops.learning.options import Channel
from swarmops.learning.policy import NetworkPolicy, load_policy, save_policy
from swarmops.learning.types import Network

ENVS, ROBOTS = 5, 4
GOAL, MESSAGES = ObservationSpec(level=2), ObservationSpec(level=3)
NETWORKS = {
    "local": Network(spec=ObservationSpec(level=1), hidden=16),
    "goal": Network(spec=GOAL, hidden=16),
    "values": Network(spec=GOAL, hidden=16, exploration=0.05),
    "memory": Network(spec=GOAL, hidden=16, memory=8),
    "messages": Network(spec=MESSAGES, hidden=16, memory=8, messages="learned"),
    "each its own weights": Network(spec=GOAL, hidden=16, robots=ROBOTS),
}
every_network = pytest.mark.parametrize("network", NETWORKS.values(), ids=NETWORKS)


def weights(network: Network) -> dict[str, Tensor]:
    """As `Learner.actor` gives them."""
    actor = Actor(network, runs=1)
    initialise(actor, [torch.Generator().manual_seed(0)])
    return {
        name: (weight[0] if network.robots is None else weight).detach().clone()
        for name, weight in actor.named_parameters()
    }


def store(folder: Path, network: Network) -> Path:
    save_policy(folder, network, weights(network), run="0" * 64, training_seed=3, decisions=1000, commit="abc")
    return folder


def look(network: Network, seed: int = 0) -> Observation:
    return observed(scene(network.spec, 1, ENVS, ROBOTS, seed=seed).map(lambda field: field[0]))


@every_network
def test_a_policy_read_back_gives_the_same_scores(network: Network, tmp_path: Path) -> None:
    before, after = NetworkPolicy(network, weights(network)), load_policy(store(tmp_path, network))
    for policy in (before, after):
        policy.reset(ENVS, ROBOTS)
    for step in range(3):
        np.testing.assert_array_equal(score(before, look(network, step)), score(after, look(network, step)))


def test_the_files_say_what_the_network_is_and_where_it_comes_from(tmp_path: Path) -> None:
    network = NETWORKS["messages"]
    policy = load_policy(store(tmp_path, network))
    assert policy.spec == network.spec
    assert policy.weights is not None
    assert policy.weights.sha256 == hashlib.sha256((tmp_path / "model.safetensors").read_bytes()).hexdigest()
    assert (policy.weights.run, policy.weights.training_seed, policy.weights.decisions) == ("0" * 64, 3, 1000)
    written = json.loads((tmp_path / "model.json").read_text())
    assert written["parameters"] == sum(tensor.numel() for tensor in weights(network).values())
    assert NetworkPolicy(network, weights(network)).weights is None  # nobody has saved them


@every_network
def test_the_scores_are_probabilities_of_what_can_be_done(network: Network) -> None:
    policy, observation = NetworkPolicy(network, weights(network)), look(network)
    policy.reset(ENVS, ROBOTS)
    scores, possible = score(policy, observation), useful(observation)
    assert (np.isfinite(scores) == possible).all()
    np.testing.assert_allclose(np.exp(scores).sum(axis=-1), 1, atol=1e-6)
    if network.exploration is not None:
        several = possible.sum(axis=-1) > 1
        np.testing.assert_allclose(np.exp(scores.max(axis=-1))[several], 0.95, atol=1e-6)


def played(network: Network, *, size: int, threads: int) -> NDArray[np.float32]:
    """The scores of three steps in twenty warehouses, `size` of them at once."""
    # Weights that are the same numbers on any processor. The first ones of a learner come from a decomposition.
    random = torch.Generator().manual_seed(0)
    exact = {name: torch.randint(-512, 513, w.shape, generator=random) / 1024 for name, w in weights(network).items()}
    seen, parts = scene(network.spec, 3, 20, 12), list[NDArray[np.float32]]()
    torch.set_num_threads(threads)
    for first in range(0, 20, size):
        policy = NetworkPolicy(network, exact)
        steps = [seen.map(lambda field, t=t, first=first: field[t, first : first + size]) for t in range(3)]
        policy.reset(len(steps[0].allowed), 12)
        parts.append(np.stack([score(policy, observed(step)) for step in steps]))
    torch.set_num_threads(1)
    return np.concatenate(parts, axis=1)


# Digests of the scores of each network, as they were when this was written.
SCORES = {
    "goal": (Network(spec=GOAL), "9871daa63c4e87c8"),
    "values": (Network(spec=GOAL, exploration=0.05), "916690cef9b79a6a"),
    "memory": (Network(spec=GOAL, memory=128), "4582e3c3ecab5a9f"),
    "learned messages": (Network(spec=MESSAGES, messages="learned"), "7da316f770f38dcd"),
    "written messages": (Network(spec=MESSAGES, messages="written"), "bbfef99ff60fe577"),
}


@pytest.mark.parametrize("name", SCORES)
def test_the_scores_are_the_same_bits_anywhere(name: str) -> None:
    """With another batch, other threads or another processor, an evaluation that was published can be played again.

    If a digest changes and PyTorch has not, the policies that were saved before do not play as they did.
    """
    network, digest = SCORES[name]
    whole = played(network, size=20, threads=1)
    for size, threads in ((20, 4), (1, 1), (7, 2)):
        np.testing.assert_array_equal(played(network, size=size, threads=threads), whole)
    assert hashlib.sha256(whole.astype("<f4").tobytes()).hexdigest()[:16] == digest


@pytest.mark.parametrize("name", ["memory", "messages"])
def test_a_warehouse_that_begins_again_forgets_and_the_others_do_not(name: str) -> None:
    network = NETWORKS[name]
    policy = NetworkPolicy(network, weights(network))
    policy.reset(ENVS, ROBOTS)
    first = score(policy, look(network))
    policy.reset(ENVS, ROBOTS, np.arange(ENVS) == 2)
    second = score(policy, look(network))
    assert (first[2] == second[2]).all()
    assert not (first[0] == second[0]).all()


def test_robots_with_weights_of_their_own_cannot_be_more(tmp_path: Path) -> None:
    policy = load_policy(store(tmp_path, NETWORKS["each its own weights"]))
    with pytest.raises(ValueError, match="4 robots, one by one, and there are 5"):
        policy.reset(ENVS, ROBOTS + 1)


def test_a_policy_that_was_not_reset_says_so() -> None:
    policy = NetworkPolicy(NETWORKS["goal"], weights(NETWORKS["goal"]))
    with pytest.raises(ValueError, match="`reset` prepared"):
        score(policy, look(NETWORKS["goal"]))
    with pytest.raises(ValueError, match="cannot leave any out"):
        policy.reset(ENVS, ROBOTS, np.arange(ENVS) == 2)


# What a stranger may have written.


def forge(folder: Path, data: bytes) -> None:
    """Put other bytes in place of the weights, and say so in `model.json`."""
    (folder / "model.safetensors").write_bytes(data)
    model = json.loads((folder / "model.json").read_text())
    model["weights"]["sha256"] = hashlib.sha256(data).hexdigest()
    (folder / "model.json").write_text(json.dumps(model))


def test_code_inside_the_file_of_weights_is_not_run(tmp_path: Path) -> None:
    mark = tmp_path / "it-ran"
    # What `pickle` writes for an object that calls os.system when it is read, as in a `.pt` made to do harm.
    payload = f"cos\nsystem\n(S'touch {mark}'\ntR.".encode()
    assert [value for code, value, _ in pickletools.genops(payload) if code.name == "GLOBAL"] == ["os system"]
    forge(store(tmp_path, NETWORKS["goal"]), payload)
    with pytest.raises(ValueError, match="is not a safetensors file"):
        load_policy(tmp_path)
    assert not mark.exists()


def tensors(change: Callable[[dict[str, Tensor]], object]) -> Callable[[Path], None]:
    """The same file with other tensors in it."""

    def apply(folder: Path) -> None:
        stored = load((folder / "model.safetensors").read_bytes())
        change(stored)
        forge(folder, save(stored))

    return apply


def description(change: Callable[[dict[str, Any]], object]) -> Callable[[Path], None]:
    """The same `model.json` with something else in it."""

    def apply(folder: Path) -> None:
        model = json.loads((folder / "model.json").read_text())
        change(model)
        (folder / "model.json").write_text(json.dumps(model))

    return apply


def declare(kind: str, shape: list[int]) -> Callable[[Path], None]:
    """A file whose header is right for its library, with a tensor that has no numbers in it."""
    header = json.dumps({"a": {"dtype": kind, "shape": shape, "data_offsets": [0, 0]}}).encode()
    return lambda folder: forge(folder, len(header).to_bytes(8, "little") + header)


LAST = "body.last.weight"  # F32 [16, 5]
WRONG: dict[str, tuple[Callable[[Path], object], str]] = {
    "another shape": (
        tensors(lambda t: t.update({LAST: torch.zeros(16, 6)})),
        r"F32 \[16, 6\], instead of F32 \[16, 5",
    ),
    "one is missing": (tensors(lambda t: t.pop(LAST)), f"'{LAST}' is missing"),
    "there is one more": (tensors(lambda t: t.update({"other": torch.zeros(1)})), "'other' is F32"),
    "another type": (tensors(lambda t: t.update({LAST: t[LAST].half()})), "is F16"),
    "not a number": (tensors(lambda t: t[LAST].fill_(float("nan"))), "not finite numbers"),
    "a type that PyTorch lacks": (declare("F4", [0]), "'a' is F4"),
    "a size that does not fit in memory": (declare("F32", [0, 2**62, 2**62]), "'a' is F32"),
    "another file": (lambda folder: (folder / "model.safetensors").write_bytes(b""), "its SHA-256 is another one"),
    "nothing": (lambda folder: forge(folder, b""), "is not a safetensors file"),
    "noise": (lambda folder: forge(folder, b"\xff" * 1000), "is not a safetensors file"),
    "too long": (lambda folder: forge(folder, b" " * 1_000_000), "cannot have more than"),
    "a description too long": (lambda folder: (folder / "model.json").write_text(" " * 100_000), "cannot have more"),
    "another count": (description(lambda model: model.update(parameters=7)), "counts 7 weights"),
}


@pytest.mark.parametrize("name", WRONG)
def test_files_that_do_not_fit_are_refused(name: str, tmp_path: Path) -> None:
    change, complaint = WRONG[name]
    change(store(tmp_path, NETWORKS["goal"]))
    with pytest.raises(ValueError, match=complaint):
        load_policy(tmp_path)


NONSENSE: dict[str, Callable[[Path], object]] = {
    "an unknown field": description(lambda model: model.update(code="import os")),
    "a layer that nobody can hold": description(lambda model: model["network"].update(hidden=10**9)),
    "messages at level 2": description(lambda model: model["network"].update(messages="learned")),
    "a level that does not exist": description(lambda model: model["network"]["spec"].update(level=4)),
    "a sensor that sees everything": description(lambda model: model["network"]["spec"].update(sensor_range=1000)),
    "half a file": lambda folder: (folder / "model.json").write_text("{"),
}


@pytest.mark.parametrize("name", NONSENSE)
def test_a_description_that_makes_no_sense_is_refused(name: str, tmp_path: Path) -> None:
    NONSENSE[name](store(tmp_path, NETWORKS["goal"]))
    with pytest.raises(ValidationError):
        load_policy(tmp_path)


def test_a_huge_network_takes_no_memory_until_its_weights_are_there(tmp_path: Path) -> None:
    """It would need 200 GB, and the file has a few numbers."""
    huge = Network(spec=MESSAGES, hidden=4096, memory=4096, robots=255, messages="learned")
    with torch.device("meta"):
        count = sum(weight.numel() for weight in Actor(huge, runs=1).parameters())
    store(tmp_path, NETWORKS["goal"])
    description(lambda model: model.update(network=huge.model_dump(mode="json"), parameters=count))(tmp_path)
    assert 4 * count > 100e9
    with pytest.raises(ValueError, match="does not have the network"):
        load_policy(tmp_path)


# Messages that do not arrive as they were sent.


def hear(channel: Channel | None, robots: int = ROBOTS) -> NDArray[np.float32]:
    """The scores of a policy that hears all the others, in each of four steps."""
    network = NETWORKS["messages"]
    policy, scores = NetworkPolicy(network, weights(network), channel=channel), list[NDArray[np.float32]]()
    policy.reset(ENVS, robots)
    for step in range(4):
        seen = scene(MESSAGES, ENVS, robots, seed=step)
        together = replace(seen, position=torch.zeros(ENVS, robots, 2, dtype=torch.int16))
        scores.append(score(policy, observed(together)))
    return np.stack(scores)


def test_messages_can_be_silenced_shuffled_or_lost() -> None:
    sent = hear(None)
    silent, shuffled = hear(Channel(content="silent")), hear(Channel(content="shuffled"))
    half, all_lost = hear(Channel(lost=0.5)), hear(Channel(lost=1.0))
    for other in (silent, shuffled, half):
        assert (other[0] == sent[0]).all()  # nobody has said anything yet
        assert not (other[1:] == sent[1:]).all()
    assert (all_lost == silent).all()
    assert (hear(Channel(lost=0.0)) == sent).all()
    assert not (half == silent).all()


def test_the_same_seed_gives_the_same_messages() -> None:
    for channel in (Channel(content="shuffled"), Channel(lost=0.5)):
        assert (hear(channel) == hear(channel)).all()
        assert not (hear(channel) == hear(channel.model_copy(update={"seed": 1}))).all()


def test_a_shuffled_message_is_always_that_of_another() -> None:
    """Of two robots, each one always sends that of the other: there is nothing to draw."""
    shuffled = [hear(Channel(content="shuffled", seed=seed), robots=2) for seed in range(2)]
    assert (shuffled[0] == shuffled[1]).all()
    assert not (shuffled[0] == hear(None, robots=2)).all()
    assert (hear(Channel(content="shuffled"), robots=1) == hear(None, robots=1)).all()


def test_a_policy_that_says_nothing_cannot_be_silenced() -> None:
    with pytest.raises(ValueError, match="sends no messages"):
        NetworkPolicy(NETWORKS["goal"], weights(NETWORKS["goal"]), channel=Channel(content="silent"))
