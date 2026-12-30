"""Ways to turn the scores of a policy into actions, by name."""

from typing import Final

from swarmops.contracts.control import ActionRule
from swarmops.registry import Registry

ACTION_RULES: Final[Registry[ActionRule]] = Registry(__name__)
