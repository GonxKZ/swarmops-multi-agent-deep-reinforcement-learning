"""RWARE 2.0.0 as it was published: the arbiter of the rules that we share with it. It comes without types."""

import importlib
from typing import Any

import gymnasium
import numpy as np

from swarmops.contracts.grid import Cell
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Rules

_RWARE: Any = importlib.import_module("rware.warehouse")
HEADINGS: list[Any] = [_RWARE.Direction[name] for name in ("UP", "RIGHT", "DOWN", "LEFT")]  # north, east, south, west


def floor_plan(size: str) -> WarehouseMap:
    """That of `rware-tiny`, `small`, `medium` or `large`."""
    warehouse: Any = gymnasium.make(f"rware-{size}-1ag-v2", disable_env_checker=True).unwrapped
    flags = np.where(warehouse.highways, 0, Cell.STORAGE).astype(np.uint8)
    for column, row in warehouse.goals:
        flags[row, column] = Cell.STATION
    return WarehouseMap(f"rware-{size}", flags)


def warehouse_of(floor: WarehouseMap, rules: Rules) -> Any:
    """A warehouse of RWARE with our map. Where its robots start is still its own decision."""
    warehouse = _RWARE.Warehouse(
        layout="\n".join(floor.rows),
        n_agents=rules.robots,
        request_queue_size=rules.open_orders,
        sensor_range=rules.sensor_range,
        max_steps=rules.episode_steps,
        reward_type=_RWARE.RewardType.INDIVIDUAL,
        max_inactivity_steps=None,
        msg_bits=0,
        shelf_columns=1,  # these three say nothing when there is a layout
        shelf_rows=1,
        column_height=1,
    )
    warehouse.reset(seed=0)
    return warehouse
