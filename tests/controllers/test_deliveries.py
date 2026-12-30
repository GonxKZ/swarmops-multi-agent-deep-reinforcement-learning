"""What is lost because the robots get in each other's way: the same warehouses and the same orders, against robots that
go through one another."""

import pytest
from controllers.match import Match, build

from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Batch, Rules

RULES = Rules(robots=4, open_orders=4, reissue_lifted=True, episode_steps=500)


def play(controller: str, floor: WarehouseMap, simulator: str = "reference") -> tuple[float, int]:
    """The mean of twenty episodes, and how many of them deliver nothing in their second half."""
    match = Match(build(controller), RULES, Batch(envs=20, seed=1, demand_seed=1), [floor], simulator=simulator)
    match.play(250)
    halfway = match.delivered
    match.play(250)
    return float(match.delivered.mean()), int((match.delivered == halfway).sum())


@pytest.mark.slow
@pytest.mark.parametrize("size", ["tiny", "small"])
def test_little_is_lost_to_the_others(size: str, rware_maps: dict[str, WarehouseMap]) -> None:
    alone, _ = play("uncoordinated", rware_maps[size], "ghost")
    planned, stopped = play("cooperative", rware_maps[size])
    assert planned > 0.90 * alone
    assert stopped == 0
    pushed, _ = play("inheritance", rware_maps[size])
    assert pushed > 0.85 * alone
