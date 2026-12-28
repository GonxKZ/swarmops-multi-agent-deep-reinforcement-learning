"""Dispatchers, by name."""

from typing import Final

from swarmops.contracts.control import Dispatcher
from swarmops.registry import Registry

DISPATCHERS: Final[Registry[Dispatcher]] = Registry(__name__)
DEFAULT: Final = "nearest"  # for whoever does not choose
