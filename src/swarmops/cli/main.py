"""`swarmops <command>`. Every module of `swarmops.cli.commands` is found and offered by its name."""

import argparse
import importlib
import pkgutil
import sys
from collections.abc import Sequence
from importlib.metadata import version
from typing import TYPE_CHECKING, cast

from swarmops.cli import commands

if TYPE_CHECKING:
    from swarmops.cli.command import Command


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="swarmops", description="Warehouse robots that share the aisles.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {version('swarmops')}")
    choices = parser.add_subparsers(dest="command", metavar="command", required=True)
    for module in pkgutil.iter_modules(commands.__path__):
        command = cast("Command", importlib.import_module(f"{commands.__name__}.{module.name}"))
        child = choices.add_parser(module.name, help=command.HELP, description=command.HELP)
        command.configure(child)
        child.set_defaults(run=command.run)
    arguments = parser.parse_args(argv)
    try:
        return arguments.run(arguments)
    except ValueError as error:
        print(f"swarmops {arguments.command}: {error}", file=sys.stderr)
        return 1
