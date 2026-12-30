"""A component is a file of its package: nobody keeps a list."""

import importlib
import sys
from pathlib import Path

import pytest

from swarmops.contracts.config import Component, Strict
from swarmops.registry import Registry

PACKAGE = """
from swarmops.registry import Registry

THINGS = Registry(__name__)
"""
MODULE = """
from pathlib import Path

from swarmops.contracts.config import Strict
from {package} import THINGS


class Options(Strict):
    size: int = 3
    path: Path = Path("somewhere")


@THINGS.add("{name}", Options)
def build(options: Options) -> str:
    return "{name}" * options.size
"""


@pytest.fixture
def things(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> Registry[str]:
    """A package with one component per file, written for this test."""
    package = f"things_of_{request.node.name}"
    folder = tmp_path / package
    folder.mkdir()
    (folder / "__init__.py").write_text(PACKAGE)
    for name in ("ha", "ho"):
        (folder / f"{name}.py").write_text(MODULE.format(package=package, name=name))
    monkeypatch.setattr(sys, "path", [str(tmp_path), *sys.path])
    return importlib.import_module(package).THINGS


def test_every_module_of_the_package_is_found(things: Registry[str]) -> None:
    assert things.names() == ("ha", "ho")
    assert things.build(Component(name="ho", options={"size": 2})) == "hoho"
    assert things.build(Component(name="ha")) == "hahaha"


def test_the_description_has_every_default_and_no_path(things: Registry[str]) -> None:
    assert things.describe(Component(name="ha")) == Component(name="ha", options={"size": 3})


def test_mistakes_are_value_errors_that_say_what_to_write(things: Registry[str]) -> None:
    with pytest.raises(ValueError, match="'hi' is not one of ha, ho"):
        things.build(Component(name="hi"))
    with pytest.raises(ValueError, match="sise"):
        things.build(Component(name="ha", options={"sise": 2}))


def test_a_name_belongs_to_one_component(things: Registry[str]) -> None:
    things.names()
    with pytest.raises(ValueError, match="'ha' is registered twice"):
        things.add("ha", Strict)(lambda _: "")
