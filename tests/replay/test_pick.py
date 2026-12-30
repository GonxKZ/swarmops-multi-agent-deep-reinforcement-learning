"""Which episode of a file of results is shown: a rule decides, and not whoever writes the page."""

import gzip
from collections.abc import Callable
from pathlib import Path

import pytest

from swarmops.contracts.evaluation import EpisodeRow, Scenario
from swarmops.contracts.replay import Author
from swarmops.replay.pick import Pick, pick

type Rows = Callable[..., Path]


@pytest.fixture
def rows(tmp_path: Path, author: Author) -> Rows:
    """Writes a file with an episode for each number of deliveries, and numbers the warehouses from 100."""

    def write(*delivered: float, squeeze: bool = True) -> Path:
        lines = b"".join(
            EpisodeRow(
                scenario=Scenario(
                    suite="demo",
                    split="demo",
                    map="demo",
                    map_fingerprint="0",
                    seed=1,
                    demand_seed=2,
                    env=100 + number,
                    episode=0,
                ),
                players=author.players,
                rules_fingerprint="0",
                metrics={"deliveries": orders, "throughput": orders / 500},
            )
            .model_dump_json()
            .encode()
            + b"\n"
            for number, orders in enumerate(delivered)
        )
        path = tmp_path / ("episodes.jsonl.gz" if squeeze else "episodes.jsonl")
        path.write_bytes(gzip.compress(lines) if squeeze else lines)
        return path

    return write


@pytest.mark.parametrize(
    ("delivered", "best", "median", "worst"),
    [
        ((5, 9, 9, 2, 7), 101, 104, 103),
        ((4, 1, 3, 2), 100, 103, 101),  # 2 and 3 are in the middle: an episode of the file, and not a mean of two
        ((6, 6, 6), 100, 100, 100),
        ((8,), 100, 100, 100),
    ],
)
def test_the_rule_chooses(rows: Rows, delivered: tuple[int, ...], best: int, median: int, worst: int) -> None:
    for squeeze in (True, False):
        path = rows(*delivered, squeeze=squeeze)
        assert pick(path, Pick.BEST).scenario.env == best
        assert pick(path, Pick.MEDIAN).scenario.env == median
        assert pick(path, Pick.WORST).scenario.env == worst


def test_a_line_that_is_not_an_episode_is_named(rows: Rows) -> None:
    path = rows(1, 2, 3, squeeze=False)
    first, second, third = path.read_bytes().splitlines(keepends=True)
    for line, message in (
        (b'{"scenario": 1}\n', "line 2"),
        (second[:40] + b"\n", "line 2"),
        (second.replace(b"deliveries", b"returns"), r"line 2.*deliveries"),
        (b" " * 2**21, "line 2"),
    ):
        path.write_bytes(first + line + third)
        with pytest.raises(ValueError, match=message):
            pick(path, Pick.BEST)


def test_a_file_without_episodes_is_an_error(rows: Rows, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no episodes"):
        pick(rows(), Pick.BEST)
    with pytest.raises(ValueError, match="nowhere"):
        pick(tmp_path / "nowhere.jsonl.gz", Pick.BEST)
    whole = rows(1, 2, 3)
    whole.write_bytes(whole.read_bytes()[:-20])
    with pytest.raises(ValueError, match=r"episodes\.jsonl\.gz"):
        pick(whole, Pick.BEST)


def test_the_page_says_the_name_of_the_rule() -> None:
    """They are what somebody writes after `--pick`."""
    assert [str(which) for which in Pick] == ["best", "median", "worst"]
