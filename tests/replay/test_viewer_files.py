"""What Python and the viewer share: episodes that both open, and files that both refuse with the same words."""

import json
import re
from pathlib import Path
from typing import Any

import pytest

from swarmops.contracts.grid import Event, Heading
from swarmops.replay.files import read, unpack
from swarmops.replay.verify import verify

VIEWER = Path(__file__).parents[2] / "viewer"
EPISODES = sorted((VIEWER / "tests" / "episodes").glob("*.swarm.json.gz"))
BROKEN: list[dict[str, Any]] = json.loads((VIEWER / "tests" / "broken.json").read_text(encoding="utf-8"))


def spoil(case: dict[str, Any], whole: dict[str, Any]) -> bytes:
    """What `viewer/tests/broken.ts` does too: another text, or the same episode with something else in some places."""
    if "text" in case:
        return (case["text"] * case.get("times", 1)).encode(case.get("encoding", "utf-8"))

    def inside(path: str) -> tuple[Any, Any]:
        *names, last = path.split(".")
        node: Any = whole
        for name in names:
            node = node[key(node, name)]
        return node, key(node, last)

    def key(node: object, name: str) -> int | str:
        return int(name) if isinstance(node, list) else name

    for path, value in case.get("set", {}).items():
        node, name = inside(path)
        if isinstance(name, int):
            node[name : name + 1] = [value]  # the place after the last one is good too
        else:
            node[name] = value
    if "remove" in case:
        node, name = inside(case["remove"])
        del node[name]
    return json.dumps(whole).encode()


@pytest.mark.parametrize("case", BROKEN, ids=[case["name"] for case in BROKEN])
def test_a_broken_file_is_refused_with_a_message(case: dict[str, Any]) -> None:
    whole = json.loads(read(VIEWER / "tests" / "episodes" / "eventful.swarm.json.gz").model_dump_json())
    with pytest.raises(ValueError, match=re.escape(case["message"])) as refusal:
        unpack(spoil(case, whole))
    assert str(refusal.value).isprintable()


@pytest.mark.slow
@pytest.mark.parametrize("path", EPISODES, ids=lambda path: path.name)
def test_the_episodes_that_the_viewer_shows_are_what_the_simulator_plays(path: Path) -> None:
    """If this fails because the game has other rules now, `viewer_episodes.py` writes them again."""
    assert verify(read(path)) is None


def test_the_viewer_gives_the_same_number_to_every_event() -> None:
    """The contract cannot be imported from there, and a new bit without words would be shown as nothing."""
    text = (VIEWER / "src" / "grid.ts").read_text(encoding="utf-8")
    assert {name: 1 << int(bit) for name, bit in re.findall(r"^  ([A-Z_]+): 1 << (\d+),", text, re.MULTILINE)} == {
        event.name: event.value for event in Event
    }
    headings = re.search(r"HEADINGS = \[(.*)\]", text)
    assert headings
    assert re.findall(r"\"(\w+)\"", headings[1]) == [heading.name.lower() for heading in Heading]
