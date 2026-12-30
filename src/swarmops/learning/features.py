"""What a network reads: the observation of each robot, seen from the robot, as numbers that are never far from one."""

from typing import Final

import torch
from torch import Tensor, nn

from swarmops.contracts.control import ROUTE, ObservationSpec
from swarmops.contracts.grid import HEADING_SHIFT, Action, Cell, Heading, Task
from swarmops.learning.types import Inputs

_PLANES: Final = tuple(int(bit) for bit in Cell if bit is not Cell.ROBOT)  # a robot is known by its heading
_MARK_BITS: Final = 8
_BLOCKED: Final = -128  # of `ROUTE`: the robot cannot stand there
_FAR: Final = 16  # cells that count as one: the largest map of RWARE has 29 rows


class Reader(nn.Module):
    """It has no weights. The window is turned until what lies ahead of the robot is above: a corridor looks the same
    whichever way it runs, and the network does not have to learn it four times."""

    bits: Tensor
    actions: Tensor
    mark: Tensor
    turned: Tensor

    def __init__(self, spec: ObservationSpec) -> None:
        super().__init__()
        self._spec = spec
        side = 2 * spec.sensor_range + 1
        cells = side * side
        # By heading, which cell of the window goes in each place of the turned one.
        turned = torch.stack([torch.rot90(torch.arange(cells).view(side, side), k).flatten() for k in range(4)])
        for name, table in (
            ("bits", torch.tensor(_PLANES, dtype=torch.int16)),
            ("actions", torch.arange(len(Action))),
            ("mark", torch.arange(_MARK_BITS)),
            ("turned", turned),
        ):
            self.register_buffer(name, table, persistent=False)
        self.outputs = cells * (len(_PLANES) + len(Heading) + 2) + len(Heading) + 3 + len(Action) + _MARK_BITS
        if spec.level > 1:
            self.outputs += len(Task) + 3 + 2 * cells
        if spec.coordinates == "absolute":
            self.outputs += 2

    def forward(self, inputs: Inputs) -> Tensor:
        """[..., A, outputs]"""
        heading, loaded, energy, busy = inputs.body.long().unbind(dim=-1)
        order = self.turned[heading]
        parts = [
            *self._window(inputs, heading, order),
            nn.functional.one_hot(heading, len(Heading)),
            torch.stack([loaded, energy / 255, busy.clamp(max=10) / 10], dim=-1),
            self.useful(inputs),
        ]
        if self._spec.level > 1:
            parts += self._route(inputs, order)
        if self._spec.coordinates == "absolute":
            if inputs.position is None:
                raise ValueError("this network reads coordinates, and `position` is missing")
            parts.append(inputs.position / _FAR)
        return torch.cat([part.to(torch.get_default_dtype()) for part in parts], dim=-1)

    def useful(self, inputs: Inputs) -> Tensor:
        """[..., 5]: the actions that would do something if nobody got in the way. A robot can always wait."""
        return (inputs.allowed.long().unsqueeze(-1) >> self.actions & 1 != 0) | (self.actions == Action.WAIT)

    def _window(self, inputs: Inputs, heading: Tensor, order: Tensor) -> list[Tensor]:
        """What there is in each cell, and who the robots nearby are."""
        codes = inputs.window.flatten(-2).gather(-1, order)
        planes = codes.unsqueeze(-1) & self.bits != 0
        facing = (codes >> HEADING_SHIFT) - heading.unsqueeze(-1) & 3  # 0, the same way; 2, towards the other side
        robots = nn.functional.one_hot(facing, len(Heading)) * (codes & Cell.ROBOT != 0).unsqueeze(-1)
        marks = inputs.marks.long().flatten(-2).gather(-1, order)
        own = marks[..., marks.shape[-1] // 2].unsqueeze(-1)
        # Which of two robots has the larger mark breaks a tie; its bits let a network tell robots apart by number.
        larger = (marks - own).sign() * (marks != 0)
        return [planes.flatten(-2), robots.flatten(-2), marks / 255, larger, own >> self.mark & 1]

    @staticmethod
    def _route(inputs: Inputs, order: Tensor) -> list[Tensor]:
        """The task, where the goal is, what is left to do, and how much closer each cell is.

        A potential grows with what is left in a straight line, and so does the value that a critic has to learn: it is
        not bent or cut short. Of a cell, it is enough to know if it is one or two steps closer.
        """
        if inputs.route is None:
            raise ValueError("this network knows its goal, and `route` is missing")
        task, forward, right, remaining = inputs.route[..., : len(ROUTE)].long().unbind(dim=-1)
        closer = inputs.route[..., len(ROUTE) :].gather(-1, order)
        blocked = closer == _BLOCKED
        return [
            nn.functional.one_hot(task, len(Task)),
            torch.stack([forward, right, remaining / 2], dim=-1) / _FAR,
            (closer.masked_fill(blocked, 0) / 2).clamp(-1, 1),
            blocked,
        ]
