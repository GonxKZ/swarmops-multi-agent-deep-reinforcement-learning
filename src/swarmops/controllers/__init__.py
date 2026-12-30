"""Planners and trained policies, by name."""

from typing import Final

from swarmops.contracts.control import Controller
from swarmops.registry import Registry

CONTROLLERS: Final[Registry[Controller]] = Registry(__name__)
