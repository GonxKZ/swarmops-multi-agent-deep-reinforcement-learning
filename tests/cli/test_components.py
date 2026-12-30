import pytest

from swarmops import dispatchers, simulators
from swarmops.action_rules import ACTION_RULES
from swarmops.cli.main import main
from swarmops.controllers import CONTROLLERS
from swarmops.evaluation.metrics import METRICS
from swarmops.learning.learners import LEARNERS


def test_every_component_is_listed_and_the_defaults_are_marked(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["components"]) == 0
    listed = {line[:14].strip(): line[14:].split() for line in capsys.readouterr().out.splitlines()}
    assert {kind: tuple(name.rstrip("*") for name in names) for kind, names in listed.items()} == {
        "simulators": simulators.SIMULATORS.names(),
        "dispatchers": dispatchers.DISPATCHERS.names(),
        "controllers": CONTROLLERS.names(),
        "action rules": ACTION_RULES.names() or ("-",),
        "metrics": METRICS.names(),
        "learners": LEARNERS.names() or ("-",),
    }
    marked = [name for names in listed.values() for name in names if name.endswith("*")]
    assert marked == [f"{simulators.DEFAULT}*", f"{dispatchers.DEFAULT}*"]
