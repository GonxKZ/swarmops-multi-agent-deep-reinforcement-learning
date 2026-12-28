"""Learning algorithms, by name.

A module of this package only declares its options and imports its class inside the function that builds it: the list of
learners, and the command line with it, has to work without PyTorch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from swarmops.registry import Registry

if TYPE_CHECKING:
    from swarmops.learning.types import LearnerFactory

LEARNERS: Final[Registry[LearnerFactory]] = Registry(__name__)
