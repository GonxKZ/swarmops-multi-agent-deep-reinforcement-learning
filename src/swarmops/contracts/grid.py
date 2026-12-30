"""Vocabulary of the warehouse. These numbers are part of the file formats: a new meaning takes a new number."""

from enum import IntEnum, IntFlag
from typing import Final

NONE: Final = 0xFFFF  # "no shelf", "no cell" and "unreachable" in every uint16 array


class Cell(IntFlag):
    """Bits of the 16-bit code of a cell. Bits 8 and 9 hold the heading of the robot that stands on it."""

    WALL = 1
    STORAGE = 2
    STATION = 4
    CHARGER = 8
    SHELF = 16  # resting on the floor or carried by a robot
    REQUESTED = 32  # the shelf has a pending order
    ROBOT = 64
    LOADED = 128
    UNSEEN = 1 << 10  # the sensor failed there: every other bit is off. Only in windows


HEADING_SHIFT: Final = 8


class Heading(IntEnum):
    NORTH = 0
    EAST = 1
    SOUTH = 2
    WEST = 3


class Action(IntEnum):
    """Same numbers as RWARE."""

    WAIT = 0
    FORWARD = 1
    LEFT = 2
    RIGHT = 3
    TOGGLE = 4  # lift the shelf underneath, or put down the one it carries


class Event(IntFlag):
    """What happened to a robot in one step. Several bits may be set at once."""

    MOVED = 1 << 0
    TURNED = 1 << 1
    LIFTED = 1 << 2
    STOWED = 1 << 3
    DELIVERED = 1 << 4
    HIT_WALL = 1 << 5
    HIT_SHELF = 1 << 6
    LOST_RACE = 1 << 7  # another robot won the same free cell
    SWAP = 1 << 8  # the robot ahead wanted this cell
    QUEUED = 1 << 9  # the robot ahead stays, or the map stops it; with `following` off, also when it leaves
    DEPLETED = 1 << 10
    CHARGING = 1 << 11
    INVALID = 1 << 12
    BUSY = 1 << 13
    FAULT = 1 << 14
    DRAGGED = 1 << 15  # the robot ahead tried to leave and another robot stopped it


CANCELLED: Final = Event.HIT_WALL | Event.HIT_SHELF | Event.LOST_RACE | Event.SWAP | Event.QUEUED | Event.DRAGGED


class Task(IntEnum):
    """Why a robot goes where it goes."""

    IDLE = 0
    FETCH = 1
    DELIVER = 2
    STOW = 3
    CHARGE = 4


class Counter(IntEnum):
    """Columns of `StateView.counters`: totals of one robot since the episode began.

    Every step adds one to a single column from MOVED_EMPTY to DEPLETED: to WAITED when nothing came of the action.
    """

    DELIVERED = 0
    MOVED_EMPTY = 1
    MOVED_LOADED = 2
    TURNED = 3
    TOGGLED = 4
    WAITED = 5
    HIT_WALL = 6
    HIT_SHELF = 7
    LOST_RACE = 8
    SWAP = 9
    QUEUED = 10
    DRAGGED = 11
    BUSY = 12
    DEPLETED = 13
    ENERGY_SPENT = 14
    ENERGY_CHARGED = 15


class Use(IntEnum):
    """What a random draw is for. With the seed, the warehouse, the episode, the step and an index, it decides the draw.
    A new use takes a new number: renumbering would change every recorded episode."""

    START = 0  # starting cell of each robot
    HEADING = 1
    REQUEST = 2  # closed loop: sequence of requested shelves
    ARRIVALS = 3  # open loop: how many orders come in
    SHELF = 4  # open loop: which shelf each of them asks for
    TIE = 5
    FAULT = 6
    SENSOR = 7
    MARK = 8  # number that a robot shows during an episode
    POLICY = 9  # action that a policy samples when it is evaluated
