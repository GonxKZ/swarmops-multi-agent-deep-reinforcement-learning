"""The learners are listed, and their options checked, by people who have not installed PyTorch."""

import subprocess
import sys

import pytest
from pydantic import JsonValue, ValidationError

from swarmops.contracts.config import Component
from swarmops.learning.learners import LEARNERS

WITHOUT_PYTORCH = """
import sys
sys.modules["torch"] = None  # an import of it fails, as if it were not installed
from swarmops.cli.main import main
from swarmops.contracts.config import Component
from swarmops.learning.learners import LEARNERS
from swarmops.learning.options import Channel
main(["components"])
print(LEARNERS.options(Component(name="mappo", options={"entropy": [0.1, 0.01]})).entropy)
"""


def test_the_five_are_listed_and_checked_without_pytorch() -> None:
    ended = subprocess.run([sys.executable, "-c", WITHOUT_PYTORCH], capture_output=True, text=True, check=False)  # noqa: S603
    assert ended.returncode == 0, ended.stderr
    *kinds, entropy = ended.stdout.splitlines()
    assert next(line for line in kinds if line.startswith("learners")).split()[1:] == [
        "idqn",
        "ippo",
        "mappo",
        "qmix",
        "vdn",
    ]
    assert entropy == "(0.1, 0.01)"


@pytest.mark.parametrize(
    ("name", "options"),
    [
        ("ippo", {"learning_rates": 1e-3}),
        ("ippo", {"learning_rate": 0}),
        ("mappo", {"learning_rate": []}),
        ("mappo", {"exploration": 0.05}),
        ("qmix", {"clip": 0.2}),
        ("vdn", {"exploration_decay": 0}),
        ("idqn", {"discount": 1.0}),
    ],
)
def test_an_option_that_does_not_exist_or_makes_no_sense_is_an_error(name: str, options: dict[str, JsonValue]) -> None:
    with pytest.raises(ValidationError):
        LEARNERS.options(Component(name=name, options=options))
