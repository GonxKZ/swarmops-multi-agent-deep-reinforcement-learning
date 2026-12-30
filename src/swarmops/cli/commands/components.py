"""What there is to choose from."""

import argparse

from swarmops import dispatchers, simulators
from swarmops.action_rules import ACTION_RULES
from swarmops.controllers import CONTROLLERS
from swarmops.evaluation.metrics import METRICS
from swarmops.learning.learners import LEARNERS

HELP = "list the simulators, dispatchers, controllers, action rules, metrics and learners"


def configure(parser: argparse.ArgumentParser) -> None:
    parser.epilog = "* is the one that plays when nobody chooses."


def run(arguments: argparse.Namespace) -> int:
    del arguments
    kinds = [
        ("simulators", simulators.SIMULATORS, simulators.DEFAULT),
        ("dispatchers", dispatchers.DISPATCHERS, dispatchers.DEFAULT),
        ("controllers", CONTROLLERS, None),
        ("action rules", ACTION_RULES, None),
        ("metrics", METRICS, None),
        ("learners", LEARNERS, None),
    ]
    for kind, registry, default in kinds:
        names = [f"{name}*" if name == default else name for name in registry.names()]
        print(f"{kind:<14}{'  '.join(names) or '-'}")
    return 0
