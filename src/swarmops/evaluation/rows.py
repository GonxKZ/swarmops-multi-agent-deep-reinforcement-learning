"""The files of a result: a line for each episode, and where it comes from."""

import gzip
import zlib
from collections.abc import Iterable
from pathlib import Path
from typing import Final

from pydantic import ValidationError

from swarmops.contracts.control import Weights
from swarmops.contracts.evaluation import EpisodeRow, Players, Suite
from swarmops.provenance import Environment

EPISODES: Final = "episodes.jsonl.gz"
ENVIRONMENT: Final = "env.json"
_LARGEST: Final = 2**26  # bytes once decompressed: several times what ten seeds write about 320 scenarios


class Evaluation(Environment):
    """What `env.json` says next to the rows of `swarmops evaluate`."""

    suite: Suite
    players: Players
    weights: Weights | None
    hypotheses: str | None  # the commit that wrote them last, when a test suite was opened
    rules_version: int
    batch: int  # warehouses that played at once
    threads: int
    seconds: float


def write(file: Path, rows: Iterable[EpisodeRow]) -> None:
    """The numbers with six significant digits, which is more than anybody can tell apart and half of the space."""
    lines = b"".join(f"{_rounded(row).model_dump_json()}\n".encode() for row in rows)
    file.write_bytes(gzip.compress(lines, mtime=0))


def read(file: Path) -> list[EpisodeRow]:
    """Compressed or not. Several files one after the other, such as those of the training seeds, are a file too."""
    try:
        with file.open("rb") as raw:
            packed = raw.read(2) == b"\x1f\x8b"
            raw.seek(0)
            with gzip.open(raw) if packed else raw as content:
                text = content.read(_LARGEST + 1)
    except (OSError, EOFError, zlib.error) as error:
        raise ValueError(f"{file}: {error}") from error
    if len(text) > _LARGEST:
        raise ValueError(f"{file}: it is too large to be a file of episodes")
    if not text:
        raise ValueError(f"{file}: there are no episodes in it")
    return [_parse(line, f"{file}, line {number}") for number, line in enumerate(text.splitlines(), 1)]


def _parse(line: bytes, place: str) -> EpisodeRow:
    try:
        return EpisodeRow.model_validate_json(line)
    except ValidationError as error:
        raise ValueError(f"{place}: {error}") from error


def _rounded(row: EpisodeRow) -> EpisodeRow:
    return row.model_copy(update={"metrics": {name: float(f"{value:.6g}") for name, value in row.metrics.items()}})
