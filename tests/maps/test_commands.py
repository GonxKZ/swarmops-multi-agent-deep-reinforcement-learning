"""`swarmops maps`, as a person uses it."""

from importlib.resources import files
from pathlib import Path

import pytest

from swarmops.cli.main import main
from swarmops.maps.catalogue import load_map, load_suite, names

PACKAGE = Path(str(files("swarmops.maps")))


def shown(capsys: pytest.CaptureFixture[str], *arguments: str) -> str:
    assert main(["maps", "show", *arguments]) == 0
    return capsys.readouterr().out


def test_without_a_name_it_lists_every_suite(capsys: pytest.CaptureFixture[str]) -> None:
    lines = {line.split()[0]: line.split()[1:] for line in shown(capsys).splitlines()[1:]}
    assert tuple(lines) == names("suites")
    assert lines["test-family"] == ["test", "32", "12", "12", "320", "3,000,000", "0"]
    assert lines["train-dense-08"] == ["train", "16", "8", "8", "1,000,000", "0", "5"]


def test_a_plan_is_drawn_with_its_numbers(capsys: pytest.CaptureFixture[str]) -> None:
    floor, text = load_map("rware-tiny"), shown(capsys, "rware-tiny")
    assert "\n".join(floor.rows) in text
    assert "10 x 11: 78 cells of aisle, 32 shelves, 2 stations" in text
    assert "columns 3, heights (8,), gap True" in text
    assert f"fingerprint {floor.fingerprint}" in text


def test_a_suite_is_shown_with_its_plans(capsys: pytest.CaptureFixture[str]) -> None:
    suite, text = load_suite("battery"), shown(capsys, "battery")
    assert "suite battery, of split validation: 10 scenarios in each plan" in text
    assert "rules: robots 12, open_orders 12, energy {'capacity': 600}" in text
    lines = {line.split()[0]: line.split(maxsplit=4)[1:] for line in text.splitlines()[3:]}
    assert tuple(lines) == suite.maps
    floor = load_map("battery-000")
    height, width = floor.flags.shape
    shelves = "".join(floor.rows).count("X")
    assert lines["battery-000"] == [f"{width}x{height}", str(floor.aisle_cells), str(shelves), "2 x 4"]


def test_a_plan_and_a_suite_with_the_same_name_are_both_shown(capsys: pytest.CaptureFixture[str]) -> None:
    text = shown(capsys, "demo")
    assert "suite demo" in text
    assert "plan demo" in text
    assert "drawn by hand" in text


def test_a_name_that_is_not_there_says_where_to_look(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["maps", "show", "train-999"]) == 1
    assert "'train-999' is neither a suite nor a plan: `swarmops maps show` lists" in capsys.readouterr().err


def test_a_plan_that_cannot_be_played_is_drawn_and_refused(shelf: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (shelf / "plans" / "mine.toml").write_text('rows = ["X#G", "#.."]\n')
    assert main(["maps", "show", "mine"]) == 1
    output = capsys.readouterr()
    assert "X#G\n#.." in output.out
    assert "touches no aisle" in output.err


def test_building_from_nothing_gives_the_files_of_the_repository(
    shelf: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["maps", "build"]) == 0
    built = {path.relative_to(shelf): path.read_text() for path in shelf.rglob("*.toml")}
    kept = {path.relative_to(PACKAGE): path.read_text() for path in PACKAGE.rglob("*.toml")}
    by_hand = {Path("plans/demo.toml"), Path("suites/demo.toml")}
    assert kept.keys() - built.keys() >= by_hand
    assert built == {path: kept[path] for path in built}
    assert "wrote suites/train.toml" in capsys.readouterr().out


def test_building_again_only_touches_what_is_different(shelf: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["maps", "build"])
    mine = shelf / "suites" / "open-50.toml"
    mine.write_text("somebody else's\n")
    (shelf / "suites" / "faults.toml").write_text("broken\n")
    capsys.readouterr()
    assert main(["maps", "build"]) == 0
    assert [line for line in capsys.readouterr().out.splitlines() if line.startswith("wrote")] == [
        "wrote suites/faults.toml"
    ]
    assert mine.read_text() == "somebody else's\n"
    assert load_suite("faults").rules.following is False


@pytest.mark.usefixtures("shelf")
def test_where_nobody_can_write_there_is_a_message(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def refuse(*_: object, **__: object) -> int:
        raise PermissionError("read-only file system")

    monkeypatch.setattr(Path, "write_text", refuse)
    assert main(["maps", "build"]) == 1
    assert capsys.readouterr().err.startswith("swarmops maps: the catalogue cannot be written: read-only file system")
