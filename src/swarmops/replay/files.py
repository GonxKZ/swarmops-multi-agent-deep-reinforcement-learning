"""Reads and writes `*.swarm.json.gz`. A file may come from anywhere, so all of it is checked before it is used."""

import gzip
import zlib
from collections.abc import Iterator
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict, ValidationError

from swarmops.contracts.config import Strict
from swarmops.contracts.replay import Replay
from swarmops.replay.check import check

LARGEST: Final = 32 * 2**20  # bytes once inflated, some 9000 steps of 255 robots. The viewer stops there too
_TOO_LARGE: Final = "the episode takes more than 32 MB once inflated"
_FORMAT, _VERSION = (Replay.model_fields[name].default for name in ("format", "version"))


class _Header(BaseModel):
    """What says whether the rest can be understood."""

    model_config = ConfigDict(extra="ignore", strict=True)

    format: str
    version: int


def write(replay: Replay, path: Path) -> None:
    data = pack(replay)
    try:
        path.write_bytes(data)
    except OSError as error:
        raise ValueError(f"{path}: {error.strerror}") from error


def read(path: Path) -> Replay:
    try:
        with path.open("rb") as file:
            data = file.read(LARGEST + 1)
    except OSError as error:
        raise ValueError(f"{path}: {error.strerror}") from error
    try:
        return unpack(data)
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error


def pack(replay: Replay) -> bytes:
    """The bytes of the file. What could not be read again is not written."""
    check(replay)
    text = replay.model_dump_json().encode()
    if len(text) > LARGEST:
        raise ValueError(_TOO_LARGE)
    return gzip.compress(text, 9, mtime=0)  # without the time, so that the same episode is the same file


def unpack(data: bytes) -> Replay:
    text = _inflate(data) if data.startswith(b"\x1f\x8b") else data
    if len(text) > LARGEST:
        raise ValueError(_TOO_LARGE)
    if not text:
        raise ValueError("the file is empty")
    try:
        header = _Header.model_validate_json(text)
    except ValidationError as error:
        raise ValueError(f"this is not an episode: {first_mistake(error)}") from error
    if header.format != _FORMAT:
        raise ValueError(f"this is not an episode: its format is {header.format!r}")
    if header.version != _VERSION:
        raise ValueError(f"the episode is of version {header.version}, and this program only knows version {_VERSION}")
    try:
        replay = Replay.model_validate_json(text, strict=True)
    except ValidationError as error:
        raise ValueError(first_mistake(error)) from error
    for name in _unsaid(replay):
        raise ValueError(f"{name}: it is missing, and another version of the program could take it for something else")
    check(replay)
    return replay


def _inflate(data: bytes) -> bytes:
    inflator = zlib.decompressobj(wbits=31)  # gzip, and nothing else
    try:
        text = inflator.decompress(data, LARGEST + 1)
    except zlib.error as error:
        raise ValueError("the file is damaged") from error
    if len(text) > LARGEST:
        raise ValueError(_TOO_LARGE)
    if not inflator.eof:
        raise ValueError("the file has been cut short")
    if inflator.unused_data:
        raise ValueError("the file has something else after the end of the episode")
    return text


def _unsaid(model: Strict, inside: str = "") -> Iterator[str]:
    """Fields for which the file trusts a default."""
    for name in type(model).model_fields:
        value = getattr(model, name)
        if name not in model.model_fields_set:
            yield inside + name
        elif isinstance(value, Strict):
            yield from _unsaid(value, f"{inside}{name}.")


def first_mistake(error: ValidationError) -> str:
    """Where it is and what is wrong. A key may be anything, also an order for the terminal."""
    mistake = error.errors(include_url=False, include_context=False, include_input=False)[0]
    where = ".".join(map(str, mistake["loc"])).encode("unicode_escape").decode()
    return f"{where}: {mistake['msg']}" if where else mistake["msg"]
