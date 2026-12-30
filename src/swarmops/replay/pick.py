"""Takes an episode out of a file of results by a rule, so that nobody shows the one that suits them."""

import gzip
import zlib
from collections.abc import Iterator
from enum import StrEnum
from pathlib import Path
from typing import Final

from pydantic import ValidationError

from swarmops.contracts.evaluation import EpisodeRow
from swarmops.replay.files import first_mistake

_LONGEST: Final = 2**20  # bytes of a line. Those of the study take some 2000


class Pick(StrEnum):
    """By orders delivered, and among equals the first one of the file. The median of an even number of episodes is the
    lower of the two in the middle, because it has to be one of them."""

    BEST = "best"
    MEDIAN = "median"
    WORST = "worst"


def pick(path: Path, which: Pick) -> EpisodeRow:
    rows = list(_rows(path))
    if not rows:
        raise ValueError(f"{path}: there are no episodes in it")
    delivered = sorted(row.metrics["deliveries"] for row in rows)
    wanted = delivered[{Pick.BEST: -1, Pick.MEDIAN: (len(rows) - 1) // 2, Pick.WORST: 0}[which]]
    return next(row for row in rows if row.metrics["deliveries"] == wanted)


def _rows(path: Path) -> Iterator[EpisodeRow]:
    """The lines of `episodes.jsonl`, compressed or not."""
    try:
        with path.open("rb") as raw:
            squeezed = raw.read(2) == b"\x1f\x8b"
            raw.seek(0)
            with gzip.open(raw) if squeezed else raw as file:
                for number, line in enumerate(iter(lambda: file.readline(_LONGEST + 1), b""), 1):
                    yield _row(line, f"{path}, line {number}")
    except (OSError, EOFError, zlib.error) as error:
        raise ValueError(f"{path}: {getattr(error, 'strerror', None) or error}") from error


def _row(line: bytes, where: str) -> EpisodeRow:
    if len(line) > _LONGEST:
        raise ValueError(f"{where}: it has more than {_LONGEST} bytes")
    try:
        row = EpisodeRow.model_validate_json(line, strict=True)
    except ValidationError as error:
        raise ValueError(f"{where}: {first_mistake(error)}") from error
    if "deliveries" not in row.metrics:
        raise ValueError(f"{where}: it does not say its deliveries, and they decide which one is taken")
    return row
