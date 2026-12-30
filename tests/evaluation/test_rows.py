"""The files of a result, also when they arrive damaged."""

import gzip
from pathlib import Path

import pytest

from swarmops.contracts.config import Component
from swarmops.contracts.control import Weights
from swarmops.contracts.evaluation import EpisodeRow, Players, Scenario
from swarmops.evaluation.rows import read, write


def row(env: int = 0, **metrics: float) -> EpisodeRow:
    scenario = Scenario(
        suite="demo", split="demo", map="demo", map_fingerprint="f0", seed=1, demand_seed=2, env=env, episode=0
    )
    players = Players(
        simulator=Component(name="reference"),
        dispatcher=Component(name="nearest"),
        controller=Component(name="policy", options={"rule": "sample"}),
    )
    weights = Weights(sha256="a1", run="b2", training_seed=7, decisions=1000, commit="c3")
    return EpisodeRow(scenario=scenario, players=players, weights=weights, rules_fingerprint="d4", metrics=metrics)


def test_what_is_written_can_be_read(tmp_path: Path) -> None:
    rows = [row(env, deliveries=env, order_wait_mean=0.25) for env in range(3)]
    write(tmp_path / "rows.jsonl.gz", rows)
    assert read(tmp_path / "rows.jsonl.gz") == rows
    assert len(gzip.decompress((tmp_path / "rows.jsonl.gz").read_bytes()).splitlines()) == 3


def test_numbers_have_six_digits(tmp_path: Path) -> None:
    write(tmp_path / "rows", [row(long=1 / 3, large=1_234_567, small=-1.23456789e-7, whole=12)])
    assert read(tmp_path / "rows")[0].metrics == {
        "long": 0.333333,
        "large": 1_234_570,
        "small": -1.23457e-7,
        "whole": 12,
    }


def test_the_same_rows_give_the_same_file(tmp_path: Path) -> None:
    """Neither its name nor the time are in it, so Git only sees a change when there is one."""
    for name in ("one", "other"):
        write(tmp_path / name, [row(deliveries=5)])
    assert (tmp_path / "one").read_bytes() == (tmp_path / "other").read_bytes()
    assert (tmp_path / "one").read_bytes()[4:8] == bytes(4)  # that is where gzip says when it was compressed


def test_several_files_one_after_the_other_are_a_file_too(tmp_path: Path) -> None:
    """That is how the training seeds of a method are put together: `cat seed-*/episodes.jsonl.gz`."""
    write(tmp_path / "one", [row(0)])
    write(tmp_path / "other", [row(1)])
    (tmp_path / "both").write_bytes((tmp_path / "one").read_bytes() + (tmp_path / "other").read_bytes())
    assert read(tmp_path / "both") == [row(0), row(1)]


def test_it_can_come_without_compressing(tmp_path: Path) -> None:
    (tmp_path / "rows.jsonl").write_text(f"{row(0).model_dump_json()}\n{row(1).model_dump_json()}")
    assert read(tmp_path / "rows.jsonl") == [row(0), row(1)]


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        (b"", "no episodes"),
        (gzip.compress(b""), "no episodes"),
        (gzip.compress(row().model_dump_json().encode())[:-9], "end-of-stream"),
        (gzip.compress(row().model_dump_json().encode())[:40] + b"\0" * 40, "rows"),
        (b"\x1f\x8bnothing", "rows"),
        (b"\x89PNG", "line 1"),
        (row().model_dump_json().encode() + b"\n{}\n", "(?s)line 2.*scenario"),
        (row().model_dump_json().encode() + b"\n\n", "line 2"),
        (row(x=1).model_dump_json().replace("1.0", "NaN").encode(), "(?s)line 1.*finite"),
        (row().model_dump_json().replace("{", '{"note":"?",', 1).encode(), "(?s)line 1.*note"),
        (gzip.compress(bytes(2**26 + 1), 1), "too large"),
    ],
    ids=[
        "empty",
        "empty inside",
        "cut",
        "damaged",
        "not gzip",
        "other thing",
        "wrong row",
        "gap",
        "nan",
        "extra",
        "bomb",
    ],
)
def test_a_wrong_file_says_what_is_wrong(tmp_path: Path, content: bytes, reason: str) -> None:
    (tmp_path / "rows").write_bytes(content)
    with pytest.raises(ValueError, match=reason) as found:
        read(tmp_path / "rows")
    assert str(tmp_path / "rows") in str(found.value)


@pytest.mark.parametrize("name", ["missing", "."])
def test_there_has_to_be_a_file(tmp_path: Path, name: str) -> None:
    with pytest.raises(ValueError, match=str(tmp_path)):
        read(tmp_path / name)
