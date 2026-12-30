"""What has to hold for a batch to be playable. The contracts look at each value; here they are looked at together."""

from collections.abc import Sequence

from swarmops.contracts.grid import NONE, Cell
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Batch, Layout, Rules


def check(rules: Rules, batch: Batch, maps: Sequence[WarehouseMap]) -> Layout:
    """The cells that the batch needs, or a `ValueError` that says why nobody can play it."""
    if not maps or batch.envs < 1 or batch.threads < 1:
        raise ValueError("a batch takes at least one map, one warehouse and one thread")
    if batch.first_env < 0 or batch.first_env + batch.envs > 2**64:
        raise ValueError(f"the warehouses are numbered from 0 to 2**64 - 1, and these start at {batch.first_env}")
    if not all(0 <= seed < 2**64 for seed in (batch.seed, batch.demand_seed)):
        raise ValueError("a seed is a number from 0 to 2**64 - 1")
    layout = Layout(
        height=max(floor.flags.shape[0] for floor in maps),
        width=max(floor.flags.shape[1] for floor in maps),
        border=rules.sensor_range,
    )
    if layout.stride * (layout.height + 2 * layout.border) > NONE:
        raise ValueError(f"cells are numbered with 16 bits: {layout.height}x{layout.width} and its border are too many")
    for floor in maps:
        _check_map(rules, floor)
    return layout


def _check_map(rules: Rules, floor: WarehouseMap) -> None:
    free, shelves = int((floor.flags != Cell.WALL).sum()), int((floor.flags == Cell.STORAGE).sum())
    if rules.robots > free:
        raise ValueError(f"map {floor.name!r}: {rules.robots} robots do not fit in {free} cells")
    # A delivery opens the next request at once, so there has to be another shelf to ask for: neither the one that has
    # just been delivered nor, when `reissue_lifted` is off, any that a robot carries.
    spare = 1 if rules.reissue_lifted else rules.robots
    if rules.arrivals_per_step is None and rules.open_orders + spare > shelves:
        raise ValueError(
            f"map {floor.name!r}: with {rules.robots} robots, {rules.open_orders} open orders need"
            f" {rules.open_orders + spare} shelves, and it has {shelves}"
        )
