import argparse
from importlib.metadata import version

import pytest

from swarmops.cli.command import component
from swarmops.cli.main import main
from swarmops.contracts.config import Component


def test_it_says_which_commands_there_are(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as end:
        main(["--help"])
    assert end.value.code == 0
    text = capsys.readouterr().out
    assert "components" in text
    assert "demo" in text


def test_it_says_its_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as end:
        main(["--version"])
    assert end.value.code == 0
    assert capsys.readouterr().out == f"swarmops {version('swarmops')}\n"


@pytest.mark.parametrize("arguments", [[], ["dance"], ["demo", "--colour"], ["demo", "--controller", "one:two"]])
def test_a_wrong_order_is_explained(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as end:
        main(arguments)
    assert end.value.code == 2
    assert "usage: swarmops" in capsys.readouterr().err


def test_the_reason_reaches_the_person(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["demo", "--controller", "one:two"])
    assert "key=value" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["nearest-typo", "", "../nearest", "nearest:speed=3"])
def test_a_component_that_does_not_exist_is_a_message_and_not_a_traceback(
    name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["demo", "--dispatcher", name]) == 1
    output = capsys.readouterr()
    assert output.out == ""
    assert output.err.startswith("swarmops demo: ")
    assert "nearest" in output.err or "speed" in output.err


def test_components_are_named_with_their_options() -> None:
    assert component("nearest") == Component(name="nearest")
    chosen = component("policy:path=policies/x,rule=sample,seed=3,noise=0.5,deep=true,last=null")
    assert chosen.name == "policy"
    assert chosen.options == {
        "path": "policies/x",
        "rule": "sample",
        "seed": 3,
        "noise": 0.5,
        "deep": True,
        "last": None,
    }


@pytest.mark.parametrize("text", ["policy:path", "policy:path=a,rule", "policy:seed=1,seed=2"])
def test_an_option_is_written_once_and_with_its_value(text: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError, match="key=value"):
        component(text)
