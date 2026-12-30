"""A catalogue with two small maps, and a controller that comes from a file."""

import json
from pathlib import Path

import pytest
from recording import Restless

from swarmops.contracts.config import Component, Strict
from swarmops.contracts.control import Controller, Weights
from swarmops.contracts.evaluation import Suite
from swarmops.contracts.maps import WarehouseMap
from swarmops.evaluation import match
from swarmops.maps import catalogue
from swarmops.registry import Registry

_SUITE = """
split = "{split}"
maps = ["long", "wide"]
fingerprints = {fingerprints}
episodes_per_map = 3
first_env = 100
seed = 5
demand_seed = 6
[rules]
robots = 2
open_orders = 1
reissue_lifted = true
episode_steps = 60
"""


@pytest.fixture
def suite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Suite:
    """Six scenarios of two robots. The same ones are also in `kept`, a test suite."""
    folder = tmp_path / "catalogue"
    for name in ("plans", "suites"):
        (folder / name).mkdir(parents=True)
    monkeypatch.setattr(catalogue, "_FOLDER", folder)
    floors = [WarehouseMap.from_rows("long", ["X.X..G"]), WarehouseMap.from_rows("wide", ["XX..", "...G", "XX.."])]
    for floor in floors:
        (folder / "plans" / f"{floor.name}.toml").write_text(f"rows = {json.dumps(floor.rows)}\n")
    fingerprints = json.dumps([floor.fingerprint for floor in floors])
    for name, split in (("small", "validation"), ("kept", "test")):
        (folder / "suites" / f"{name}.toml").write_text(_SUITE.format(split=split, fingerprints=fingerprints))
    return catalogue.load_suite("small")


WEIGHTS = Weights(sha256="a1", run="b2", training_seed=7, decisions=1000, commit="c3")


class Options(Strict):
    path: Path
    rule: str = "sample"


class Trained(Restless):
    """It has weights, as a policy does."""

    def __init__(self, options: Options) -> None:
        super().__init__()
        self.options, self.weights = options, WEIGHTS


@pytest.fixture
def trained(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Component:
    """How to ask for that controller, which exists only while the test lasts."""
    known = Registry[Controller]("swarmops.controllers")
    known.add("trained", Options)(Trained)
    monkeypatch.setattr(match, "CONTROLLERS", known)
    return Component(name="trained", options={"path": str(tmp_path / "weights")})
