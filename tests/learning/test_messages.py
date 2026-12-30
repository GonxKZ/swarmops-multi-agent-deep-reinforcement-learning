"""Level 3: eight bits per robot and step, heard one step later by those who are near."""

import torch
from learning.scenes import BLOCKED, plain, scene

from swarmops.contracts.control import ObservationSpec
from swarmops.contracts.grid import Heading, Task
from swarmops.learning import messages


def test_near_is_five_cells_by_rows_and_columns() -> None:
    position = torch.tensor([[10, 10], [12, 13], [13, 13], [10, 5]], dtype=torch.int16)
    assert plain(messages.near(position).int()) == [
        [0, 1, 0, 1],  # 5 cells to the second, 6 to the third, 5 to the fourth; and nobody hears itself
        [1, 0, 1, 0],
        [0, 1, 0, 0],
        [1, 0, 0, 0],
    ]


def test_a_number_becomes_a_bit_and_the_gradient_goes_through() -> None:
    numbers = torch.tensor([-3.0, -0.1, 0.1, 3.0], requires_grad=True)
    bits = messages.binary(numbers)
    assert plain(bits) == [-1, -1, 1, 1]
    (slope,) = torch.autograd.grad(bits.sum(), numbers)
    torch.testing.assert_close(slope, 1 - torch.tanh(numbers.detach()).square())


def test_what_is_said_is_heard_one_step_later_and_not_in_another_episode() -> None:
    said = torch.arange(1.0, 5.0).view(1, 4, 1, 1, 1)  # one robot says 1, 2, 3 and 4
    before = torch.tensor([9.0]).view(1, 1, 1, 1)
    restart = torch.tensor([False, False, True, False]).view(1, 4, 1)
    assert plain(messages.one_step_later(said, before, restart).flatten()) == [9, 1, 0, 3]


def test_the_message_written_by_hand() -> None:
    """Three bits of task, one of load, and the side that it wants to leave by: north, east, south or west."""
    spec = ObservationSpec(level=3)
    inputs = scene(spec, 1, 1, 4)
    assert inputs.route is not None
    # In order: north of the robot, east, south and west. Those that touch it by a corner do not matter.
    sides = {Heading.NORTH: 1, Heading.EAST: 5, Heading.SOUTH: 7, Heading.WEST: 3}
    robots = [
        (Task.DELIVER, 1, Heading.EAST, {Heading.SOUTH: 1, Heading.NORTH: -1}),
        (Task.FETCH, 0, Heading.WEST, {Heading.NORTH: 1, Heading.WEST: 1}),  # both are as good, and it looks west
        (Task.CHARGE, 0, Heading.NORTH, {Heading.EAST: BLOCKED}),  # nowhere is better than here
        (Task.STOW, 1, Heading.SOUTH, {Heading.NORTH: 2, Heading.SOUTH: 1}),
    ]
    inputs.route.zero_()
    inputs.route[..., 4] = 9  # a corner
    for robot, (task, loaded, heading, closer) in enumerate(robots):
        inputs.body[0, 0, robot, :2] = torch.tensor([heading, loaded])
        inputs.route[0, 0, robot, 0] = task
        for side, cells in closer.items():
            inputs.route[0, 0, robot, 4 + sides[side]] = cells
    expected = [
        [0, 1, 0, 1, 0, 0, 1, 0],
        [0, 0, 1, 0, 0, 0, 0, 1],
        [1, 0, 0, 0, 0, 0, 0, 0],
        [0, 1, 1, 1, 1, 0, 0, 0],
    ]
    assert plain(messages.written(inputs)[0, 0]) == [[2 * bit - 1 for bit in robot] for robot in expected]
