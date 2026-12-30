"""One page with the viewer and the episodes, that anybody opens with two clicks."""

import base64
from html.parser import HTMLParser
from pathlib import Path

import pytest

from swarmops.contracts.replay import Replay
from swarmops.replay.bundle import bundle
from swarmops.replay.files import unpack, write


class Blocks(HTMLParser):
    """The episodes of a page: name and content. Every other tag is only counted."""

    def __init__(self, page: str) -> None:
        super().__init__()
        self.episodes: list[tuple[str, str]] = []
        self.tags: list[str] = []
        self._name: str | None = None
        self.feed(page)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append(tag)
        self._name = dict(attrs).get("data-episode") if tag == "script" else None

    def handle_data(self, data: str) -> None:
        if self._name is not None:
            self.episodes.append((self._name, data))
            self._name = None


def test_the_page_carries_the_episodes(replay: Replay, tmp_path: Path) -> None:
    first, second = tmp_path / "policy.swarm.json.gz", tmp_path / "planner.swarm.json.gz"
    write(replay, first)
    write(replay, second)
    empty, page = Blocks(bundle([])), Blocks(bundle([first, second]))
    assert [name for name, _ in page.episodes] == ["policy.swarm.json.gz", "planner.swarm.json.gz"]
    for _, text in page.episodes:
        assert unpack(base64.b64decode(text, validate=True)) == replay
    assert empty.episodes == []
    assert len(page.tags) == len(empty.tags) + 2  # and nothing else


def test_a_name_is_never_part_of_the_page(replay: Replay, tmp_path: Path) -> None:
    hostile = """"><img src=x onerror=alert(1)>'&<!--.swarm.json.gz"""
    write(replay, tmp_path / hostile)
    page, empty = Blocks(bundle([tmp_path / hostile])), Blocks(bundle([]))
    assert [name for name, _ in page.episodes] == [hostile]
    assert page.tags.count("img") == empty.tags.count("img")


def test_a_damaged_episode_does_not_get_into_a_page(tmp_path: Path) -> None:
    (tmp_path / "bad.swarm.json.gz").write_bytes(b"nothing")
    with pytest.raises(ValueError, match=r"bad\.swarm\.json\.gz"):
        bundle([tmp_path / "bad.swarm.json.gz"])
