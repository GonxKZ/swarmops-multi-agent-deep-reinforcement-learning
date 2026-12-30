"""`docs/mapas.md`, followed to the letter: what it tells to write passes the check, and is drawn as it shows."""

import re
from pathlib import Path

import pytest

from swarmops.cli.main import main
from swarmops.maps.audit import NUMBERS
from swarmops.maps.generator import BlockPlan

GUIDE = (Path(__file__).parents[2] / "docs" / "mapas.md").read_text(encoding="utf-8")


def test_the_files_of_the_guide_can_be_added(copy: Path, capsys: pytest.CaptureFixture[str]) -> None:
    written = re.findall(r"```toml\n# src/swarmops/maps/(\S+)\n(.*?)```", GUIDE, re.DOTALL)
    assert {path.split("/")[0] for path, _ in written} == {"plans", "suites"}
    for path, text in written:
        assert not (copy / path).exists()
        (copy / path).write_text(text)
    assert main(["maps", "check"]) == 0
    shown = re.findall(r"```text\n\$ uv run --no-sync swarmops (maps show \S+)\n(.*?)```", GUIDE, re.DOTALL)
    assert shown
    for order, output in shown:
        capsys.readouterr()
        assert main(order.split()) == 0
        assert capsys.readouterr().out == output


def test_the_tables_of_the_guide_say_what_the_code_does() -> None:
    keys = dict(re.findall(r"^\| `(\w+)` \|.*\| (.+) \|$", GUIDE, re.MULTILINE))
    assert set(BlockPlan.model_fields) <= set(keys)
    for name, field in BlockPlan.model_fields.items():
        optional = "No" if field.default is False else str(field.default)
        assert keys[name] == ("Hace falta" if field.is_required() else optional), name
    numbers = re.findall(r"^\| `(\w+)` \|.*\| De ([\d.]+) a ([\d.]+) \|$", GUIDE, re.MULTILINE)
    ranges = {split: [int(number.replace(".", "")) for number in limits] for split, *limits in numbers}
    assert ranges == {split: [own[0], own[-1]] for split, own in NUMBERS.items()}
