"""The rules of movement as drawings. The reference plays them all, and RWARE 2.0.0 those where it has the same rule.

    > < ^ v   empty robot that wants to advance    e w n s   the same, under a shelf
    E W N S   loaded robot that wants to advance   o  robot that waits    x  shelf on the floor

After the step, the drawing shows where everybody is, and one letter per robot, in reading order, what became of it.
"""

from typing import NamedTuple

import pytest
from published import HEADINGS, warehouse_of

from swarmops.contracts.grid import Action, Event, Heading
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Batch, Rules, Tie
from swarmops.simulators.warehouse import Warehouse

OUTCOMES = {
    Event.MOVED: "M",
    Event.HIT_WALL: "W",
    Event.HIT_SHELF: "H",
    Event.LOST_RACE: "L",
    Event.SWAP: "S",
    Event.QUEUED: "Q",
    Event.DRAGGED: "D",
    Event(0): "-",
}
EMPTY, UNDER, LOADED = "^>v<", "nesw", "NESW"  # by heading


class Case(NamedTuple):
    before: str
    after: str
    outcomes: str
    in_rware: bool = True
    following: bool = True


CASES = {
    "a line advances together": Case(">>.", ".>>", "MM"),
    "the edge stops the whole line": Case(">>>", ">>>", "DQW"),
    "a robot that waits stops the line": Case(">>o.", ">>o.", "DQ-"),
    "two face to face do not cross": Case(".><.", ".><.", "SS"),
    "nor do those behind them": Case(">><<", ">><<", "DSSD"),
    "a ring of four turns": Case(">v/^<", "^>/<v", "MMMM"),
    "whoever wants to join the ring waits": Case(">>v/.^<", ">^>/.<v", "LMMMM"),
    "at a junction the longest line wins": Case(">>.../..^..", ".>>../..^..", "MML"),
    "a longer line from the side wins": Case(".>.../..^../..^..", ".>^../..^../.....", "LMM"),
    "the loser holds up those behind it": Case(">>.../..^../..^../..^..", ">>^../..^../..^../.....", "DLMMM"),
    "a tie goes to the lowest number": Case(">.<", ".><", "ML", in_rware=False),
    "an empty robot passes under a shelf": Case(">x.", ".e.", "M"),
    "a loaded robot does not": Case("Ex.", "Ex.", "H"),
    "not even if the robot below leaves": Case("Ee.", "Ex>", "HM"),
    "a loaded robot follows a loaded one": Case("EE.", ".EE", "MM"),
    "loaded and empty follow each other": Case("E>.", ".E>", "MM"),
    "loaded robots in a ring": Case("ES/NW", "NE/WS", "MMMM"),
    "face to face with a loaded robot": Case("E<", "E<", "SS"),
    "without following, who goes behind waits": Case(">>.", ">.>", "QM", in_rware=False, following=False),
    "and no ring turns": Case(">v/^<", ">v/^<", "QQQQ", in_rware=False, following=False),
}

type Place = tuple[int, int]


class Actor(NamedTuple):
    place: Place
    heading: Heading
    load: int | None
    action: Action


class Scene(NamedTuple):
    """The drawing, on top of an empty row and of another one with the station and the places of the lifted shelves."""

    floor: WarehouseMap
    height: int  # of the drawing
    actors: list[Actor]
    shelves: list[Place]

    @classmethod
    def read(cls, drawing: str) -> "Scene":
        rows = drawing.split("/")
        marks = [((r, c), mark) for r, row in enumerate(rows) for c, mark in enumerate(row)]
        on_the_floor = [place for place, mark in marks if mark in "x" + UNDER]
        lifted = [place for place, mark in marks if mark in LOADED]
        width = max(len(rows[0]), len(lifted) + 1)
        plan = ["".join("X" if (r, c) in on_the_floor else "." for c in range(width)) for r in range(len(rows))]
        plan += ["." * width, ("X" * len(lifted)).ljust(width - 1, "." if on_the_floor or lifted else "X") + "G"]
        actors: list[Actor] = []
        for place, mark in marks:
            if mark in LOADED:
                shelf = len(on_the_floor) + lifted.index(place)  # shelves are numbered in reading order
                actors.append(Actor(place, Heading(LOADED.index(mark)), shelf, Action.FORWARD))
            elif mark in EMPTY + UNDER:
                actors.append(Actor(place, Heading((EMPTY + UNDER).index(mark) % 4), None, Action.FORWARD))
            elif mark == "o":
                actors.append(Actor(place, Heading.NORTH, None, Action.WAIT))
        floor = WarehouseMap.from_rows("drawing", plan)
        homes = [(r, c) for r, row in enumerate(floor.rows) for c, mark in enumerate(row) if mark == "X"]
        return cls(floor, len(rows), actors, [*on_the_floor, *lifted, *homes[len(on_the_floor) + len(lifted) :]])

    def draw(self, drawing: str, places: list[Place], headings: list[int], shelves: list[Place]) -> str:
        """The same drawing, with the robots and the shelves where they are now."""
        lifted = {actor.load for actor in self.actors}
        resting = {place for shelf, place in enumerate(shelves) if shelf not in lifted}
        rows = [
            ["x" if (r, c) in resting else "." for c in range(len(row))] for r, row in enumerate(drawing.split("/"))
        ]
        for actor, (r, c), heading in zip(self.actors, places, headings, strict=True):
            marks = LOADED if actor.load is not None else UNDER if (r, c) in resting else EMPTY
            rows[r][c] = marks[heading] if actor.action is Action.FORWARD else "o"
        return "/".join("".join(row) for row in rows)


def rules_of(scene: Scene, *, following: bool = True) -> Rules:
    return Rules(robots=len(scene.actors), open_orders=1, arrivals_per_step=0.0, tie=Tie.INDEX, following=following)


def in_the_reference(scene: Scene, *, following: bool) -> tuple[list[Place], list[int], list[Place], str]:
    warehouse = Warehouse(rules_of(scene, following=following), scene.floor, Batch(), env=0)
    for robot, actor in zip(warehouse.robots, scene.actors, strict=True):
        robot.cell, robot.heading, robot.load = actor.place, actor.heading, actor.load
    warehouse.shelves = list(scene.shelves)
    warehouse.step([actor.action for actor in scene.actors])
    outcomes = "".join(OUTCOMES[robot.events] for robot in warehouse.robots)
    return (
        [robot.cell for robot in warehouse.robots],
        [r.heading for r in warehouse.robots],
        warehouse.shelves,
        outcomes,
    )


def in_rware(scene: Scene) -> tuple[list[Place], list[int], list[Place]]:
    warehouse = warehouse_of(scene.floor, rules_of(scene))
    for shelf, (row, column) in zip(warehouse.shelfs, scene.shelves, strict=True):
        shelf.x, shelf.y = column, row
    for agent, actor in zip(warehouse.agents, scene.actors, strict=True):
        (agent.y, agent.x), agent.dir = actor.place, HEADINGS[actor.heading]
        agent.carrying_shelf = None if actor.load is None else warehouse.shelfs[actor.load]
    warehouse._recalc_grid()  # noqa: SLF001 - there is no other way to put its robots somewhere
    warehouse.step([int(actor.action) for actor in scene.actors])
    robots, shelves = warehouse.agents, warehouse.shelfs
    return [(a.y, a.x) for a in robots], [HEADINGS.index(a.dir) for a in robots], [(s.y, s.x) for s in shelves]


@pytest.mark.parametrize("name", CASES)
def test_the_reference_plays_it_as_drawn(name: str) -> None:
    case = CASES[name]
    scene = Scene.read(case.before)
    places, headings, shelves, outcomes = in_the_reference(scene, following=case.following)
    assert (scene.draw(case.before, places, headings, shelves), outcomes) == (case.after, case.outcomes)


@pytest.mark.parametrize("name", [name for name, case in CASES.items() if case.in_rware])
def test_rware_plays_it_as_drawn(name: str) -> None:
    case = CASES[name]
    scene = Scene.read(case.before)
    assert scene.draw(case.before, *in_rware(scene)) == case.after
