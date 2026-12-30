"""Writes the episodes that the tests of the viewer open: `uv run python tests/replay/viewer_episodes.py`.

It has to be done whenever the rules of the game go up a version, and `test_viewer_files.py` plays them again to say so.
The viewer has to show what the simulator does, so none of them is made by hand.
"""

from pathlib import Path
from typing import Final

from swarmops.contracts.config import Component
from swarmops.contracts.evaluation import Players, Suite
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.replay import Author
from swarmops.contracts.simulation import Batch, Energy, Rules, Simulator
from swarmops.controllers import CONTROLLERS
from swarmops.dispatchers import DISPATCHERS
from swarmops.evaluation.runner import play
from swarmops.maps.catalogue import load_suite, open_suite
from swarmops.replay.files import write
from swarmops.replay.record import record
from swarmops.simulators import SIMULATORS

FOLDER: Final = Path(__file__).parents[2] / "viewer" / "tests" / "episodes"

BAY: Final = WarehouseMap.from_rows("bay", ("..........", ".XX.XX.XX.", ".XX.XX.XX.", "...#......", "C...GG...C"))
EVERYTHING: Final = Rules(
    robots=4,
    open_orders=6,
    arrivals_per_step=0.2,
    episode_steps=150,
    energy=Energy(capacity=120),
    lift_steps=2,
    service_steps=2,
    fault_probability=0.01,
    fault_steps=5,
)
_AISLE, _RACKS = "." * 25, "." + ".".join(["XX"] * 8) + "."
HALL: Final = WarehouseMap.from_rows(
    "hall",
    (_AISLE, *(row for _ in range(4) for row in (_RACKS, _RACKS, _RACKS, _AISLE)), "." * 10 + "GGGGG" + "." * 10),
)


def main() -> None:
    demo = load_suite("demo")
    for name, simulator in (("uncoordinated", "reference"), ("ghost", "ghost")):
        _write(name, simulator, demo, open_suite(demo, SIMULATORS.build(Component(name=simulator)), count=1))
    # Robots that go through each other: all of them move all the time, and that is what takes longest to draw.
    for name, simulator, floor, rules in (
        ("eventful", "reference", BAY, EVERYTHING),
        ("crowded", "ghost", HALL, Rules(robots=64, open_orders=64)),
    ):
        suite = Suite(
            name=name,
            split="demo",
            maps=(floor.name,),
            fingerprints=(floor.fingerprint,),
            rules=rules,
            episodes_per_map=1,
            first_env=4_900_014,  # there, the robots of `eventful` break down, run out of energy and charge
            seed=5,
            demand_seed=8,
        )
        batch = Batch(1, suite.first_env, suite.seed, suite.demand_seed)
        _write(name, simulator, suite, SIMULATORS.build(Component(name=simulator))(rules, batch, [floor]))


def _write(name: str, simulator: str, suite: Suite, opened: Simulator) -> None:
    dispatcher, controller = Component(name="nearest"), Component(name="uncoordinated")
    (trace,) = play(opened, DISPATCHERS.build(dispatcher), player := CONTROLLERS.build(controller), suite)
    players = Players(simulator=Component(name=simulator), dispatcher=dispatcher, controller=controller)
    author = Author(players=players, level=player.level)
    write(record(trace, author, opened.rules_version), FOLDER / f"{name}.swarm.json.gz")


if __name__ == "__main__":
    main()
