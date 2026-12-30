"""What a network reads of an observation: all that it says, seen from the robot."""

from collections.abc import Callable
from dataclasses import replace

import pytest
import torch
from learning.scenes import BLOCKED, plain, scene
from torch import Tensor

from swarmops.contracts.control import BODY, ROUTE, ObservationSpec
from swarmops.contracts.grid import HEADING_SHIFT, Action, Cell, Heading
from swarmops.learning.features import Reader
from swarmops.learning.types import Inputs

GOAL = ObservationSpec(level=2)
SPECS = [
    ObservationSpec(level=1),
    GOAL,
    ObservationSpec(level=3),
    ObservationSpec(level=1, coordinates="absolute", identity="index"),
    ObservationSpec(level=2, sensor_range=3),
]


@pytest.mark.parametrize("spec", SPECS, ids=str)
def test_every_number_is_small(spec: ObservationSpec) -> None:
    """With inputs of very different sizes, the first layer would only look at the largest."""
    reader = Reader(spec)
    seen = reader(scene(spec, 2, 50, 4))
    assert seen.shape == (2, 50, 4, reader.outputs)
    assert seen.abs().max() <= 2


@pytest.mark.parametrize("turns", [1, 2, 3])
def test_the_robot_looks_ahead_whatever_its_heading(turns: int) -> None:
    """Turn the whole world, robots included: only the compass changes."""
    spec = ObservationSpec(level=2, sensor_range=2)
    before = scene(spec, 1, 40, 3)
    assert before.route is not None

    def turned(window: Tensor) -> Tensor:
        return torch.rot90(window, -turns, dims=(-2, -1))  # clockwise, like the headings

    robots, highest = before.window & Cell.ROBOT != 0, (len(Heading) << HEADING_SHIFT) - 1
    window = (before.window + robots * (turns << HEADING_SHIFT) & highest).short()  # after west comes north
    body, side = before.body.clone(), 2 * spec.sensor_range + 1
    body[..., BODY.index("heading")] = (body[..., BODY.index("heading")] + turns) % 4
    gains = turned(torch.unflatten(before.route[..., len(ROUTE) :], -1, (side, side))).flatten(-2)
    after = replace(
        before,
        window=turned(window),
        marks=turned(before.marks),
        body=body,
        route=torch.cat([before.route[..., : len(ROUTE)], gains], dim=-1),
    )
    reader = Reader(spec)
    one, other = reader(before), reader(after)
    changed = (one != other).flatten(0, -2).any(0)
    assert changed.sum() == len(Heading)
    kept = torch.logical_not(changed)
    assert torch.equal(one[..., kept], other[..., kept])


def test_the_cell_ahead_of_a_robot_that_looks_north_is_the_one_above() -> None:
    inputs = scene(ObservationSpec(level=1), 1, 1, 1)
    inputs.window.zero_()
    inputs.body[..., BODY.index("heading")] = Heading.NORTH
    reader, columns = Reader(ObservationSpec(level=1)), {}
    for name, cell in (("ahead", (0, 1)), ("right", (1, 2))):
        other = inputs.window.clone()
        other[0, 0, 0, *cell] = Cell.WALL
        columns[name] = plain((reader(replace(inputs, window=other)) != reader(inputs)).nonzero()[:, -1])
    east = inputs.body.clone()
    east[..., BODY.index("heading")] = Heading.EAST
    looking = replace(inputs, body=east)
    other = inputs.window.clone()
    other[0, 0, 0, 1, 2] = Cell.WALL  # to the east: ahead of a robot that looks there
    changed = plain((reader(replace(looking, window=other)) != reader(looking)).nonzero()[:, -1])
    assert changed == columns["ahead"] != columns["right"]


def change(field: str, *place: int, to: Callable[[Tensor], Tensor | int]) -> Callable[[Inputs], None]:
    """Give another value to one number of what the first robot sees."""

    def apply(inputs: Inputs) -> None:
        values = getattr(inputs, field)[0, 0, 0]
        values[place] = to(values[place])

    return apply


FIELDS = {
    **{
        f"cell {bit.name}": change("window", 0, 2, to=lambda code, bit=bit: code ^ bit)
        for bit in Cell
        if bit is not Cell.ROBOT
    },
    "heading of a robot nearby": change("window", 0, 0, to=lambda _: Cell.ROBOT | Heading.WEST << HEADING_SHIFT),
    "a robot nearby": change("window", 0, 0, to=lambda _: 0),
    "its mark": change("marks", 0, 0, to=lambda mark: mark ^ 1),
    "mark of the robot": change("marks", 1, 1, to=lambda mark: mark ^ 2),
    **{name: change("body", BODY.index(name), to=lambda value: value ^ 1) for name in BODY},
    **{
        f"useful {action.name}": change("allowed", to=lambda bits, action=action: bits ^ (1 << action))
        for action in Action
        if action is not Action.WAIT
    },
    **{name: change("route", ROUTE.index(name), to=lambda value: value ^ 1) for name in ROUTE},
    "cell that is closer": change("route", len(ROUTE) + 3, to=lambda _: 1),
    "blocked cell": change("route", len(ROUTE) + 3, to=lambda _: BLOCKED),
}


@pytest.mark.parametrize("name", FIELDS)
def test_nothing_that_a_robot_knows_is_lost(name: str) -> None:
    before, after = scene(GOAL, 1, 1, 2), scene(GOAL, 1, 1, 2)
    for inputs in (before, after):
        inputs.window[0, 0, 0, 0, 0] = Cell.ROBOT | Heading.EAST << HEADING_SHIFT
        assert inputs.route is not None
        inputs.route[0, 0, 0, len(ROUTE) + 3] = 0
    FIELDS[name](after)
    reader = Reader(GOAL)
    changed = (reader(before) != reader(after)).any(-1)
    assert plain(changed) == [[[True, False]]]  # and the other robot has not noticed


def test_only_a_network_with_coordinates_reads_the_position() -> None:
    for coordinates in ("relative", "absolute"):
        spec = ObservationSpec(level=3, coordinates=coordinates)
        before, after = scene(spec, 1, 5, 2), scene(spec, 1, 5, 2)
        assert after.position is not None
        after.position += 1
        assert torch.equal(Reader(spec)(before), Reader(spec)(after)) == (coordinates == "relative")


@pytest.mark.parametrize(
    ("spec", "field"), [(GOAL, "route"), (ObservationSpec(level=1, coordinates="absolute"), "position")]
)
def test_what_is_missing_is_named(spec: ObservationSpec, field: str) -> None:
    with pytest.raises(ValueError, match=field):
        Reader(spec)(replace(scene(spec, 1, 1, 1), **{field: None}))
