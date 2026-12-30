"""`docs/algoritmos.md` has numbers that nobody would remember to change."""

from pathlib import Path

import pytest
import torch
from learning.scenes import play, scene

from swarmops.contracts.config import Component
from swarmops.contracts.control import ObservationSpec
from swarmops.learning.actor import Actor
from swarmops.learning.learners import LEARNERS
from swarmops.learning.types import Network, Shape

DOCUMENT = (Path(__file__).parents[2] / "docs" / "algoritmos.md").read_text(encoding="utf-8")
LOCAL, GOAL, MESSAGES = (ObservationSpec(level=level) for level in (1, 2, 3))
NETWORKS = {
    "Nivel 1": Network(spec=LOCAL),
    "Nivel 2": Network(spec=GOAL),
    "Nivel 2, con memoria de 128": Network(spec=GOAL, memory=128),
    "Nivel 3, mensajes aprendidos": Network(spec=MESSAGES, messages="learned"),
    "Nivel 3, mensajes escritos a mano": Network(spec=MESSAGES, messages="written"),
}


@pytest.mark.parametrize("name", NETWORKS)
def test_it_tells_what_each_network_reads_and_how_many_weights_it_has(name: str) -> None:
    actor = Actor(NETWORKS[name], runs=1)
    row = next(line for line in DOCUMENT.splitlines() if line.startswith(f"| {name} |"))
    _, reads, weights = (cell.strip() for cell in row.strip("|").split("|"))
    assert reads.split()[0] == str(actor.reader.outputs)
    assert weights == f"{sum(weight.numel() for weight in actor.parameters()):,}".replace(",", ".")


@pytest.mark.parametrize("name", ["ippo", "mappo", "idqn", "vdn", "qmix"])
def test_it_explains_every_algorithm_and_the_figures_that_it_gives(name: str) -> None:
    assert f"| `{name}` |" in DOCUMENT
    shape = Shape(seeds=(0,), spec=LOCAL, central=0, robots=2)
    learner = LEARNERS.build(Component(name=name, options={"hidden": 4}))(shape, torch.device("cpu"))
    figures = learner.learn(play(learner, scene(LOCAL, 1, 2, 4, 2), torch.zeros_like))
    assert [figure for figure in figures if f"`{figure}`" not in DOCUMENT] == []
