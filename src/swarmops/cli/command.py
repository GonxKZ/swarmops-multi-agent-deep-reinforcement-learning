"""What a module of `swarmops.cli.commands` defines, and how a component is named on the command line."""

import argparse
import json
from typing import Protocol

from pydantic import JsonValue

from swarmops.contracts.config import Component


class Command(Protocol):
    """A module matches this protocol by defining the three names. The name of the module is the name of the command."""

    @property
    def HELP(self) -> str: ...  # noqa: N802 - a constant of the module

    def configure(self, parser: argparse.ArgumentParser) -> None: ...

    def run(self, arguments: argparse.Namespace) -> int:
        """Return 0, or 1 when a check has failed. `main` shows a `ValueError` as a message, without traceback."""
        ...


def component(text: str) -> Component:
    """Read `name` or `name:key=value,key=value`, as in `policy:path=policies/mappo-goal,rule=sample`."""
    name, _, rest = text.partition(":")
    pairs = [pair.partition("=") for pair in rest.split(",") if pair]
    if not all(equals for _, equals, _ in pairs):
        raise ValueError(f"{text!r}: options are written key=value")
    return Component(name=name, options={key: _read(value) for key, _, value in pairs})


def _read(value: str) -> JsonValue:
    """Numbers, booleans and null as JSON, anything else as text. The options of the component have the last word."""
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value
