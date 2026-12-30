"""Simulators, by name. They all play the same game, step by step, except the one where robots go through each other."""

from typing import Final

from swarmops.contracts.simulation import SimulatorFactory
from swarmops.registry import Registry

SIMULATORS: Final[Registry[SimulatorFactory]] = Registry(__name__)
DEFAULT: Final = "reference"  # for whoever does not choose
