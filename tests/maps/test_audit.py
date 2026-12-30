"""`maps check` finds what somebody breaks in the catalogue, whether by hand or by changing the code that draws it."""

import re
import shutil
from pathlib import Path

import pytest

from swarmops.cli.main import main
from swarmops.maps import catalogue
from swarmops.maps.audit import problems


def change(file: Path, pattern: str, new: str) -> None:
    text, times = re.subn(pattern, new, file.read_text(), count=1, flags=re.MULTILINE)
    assert times == 1, pattern
    file.write_text(text)


def add_suite(folder: Path, name: str, like: str, **changes: str) -> None:
    """A suite that `maps build` knows nothing about, such as those that will fix their pace later."""
    shutil.copy(folder / "suites" / f"{like}.toml", folder / "suites" / f"{name}.toml")
    for key, value in changes.items():
        change(folder / "suites" / f"{name}.toml", rf"^{key} = (\[[^\]]*\]|.*)$", f"{key} = {value}")


def test_the_catalogue_of_the_package_is_right() -> None:
    assert list(problems()) == []


def test_one_more_suite_is_looked_at_without_touching_any_code(copy: Path) -> None:
    add_suite(copy, "open-50", "faults", first_env="2005000")
    assert list(problems()) == []
    change(copy / "suites" / "open-50.toml", r'^  "[0-9a-f]{64}"', f'  "{"0" * 64}"')
    assert any("open-50" in problem and "validation-000" in problem for problem in problems())


@pytest.mark.parametrize(
    ("file", "pattern", "new", "reason"),
    [
        # Of a set that the code draws
        ("plans/train.toml", r"stations = 3", "stations = 4", r"plans/train\.toml is not what `swarmops maps build`"),
        ("plans/train.toml", r"stations = 3", "stations = 4", r"suite 'train'.*'train-\d+'.*is not the one"),
        ("suites/validation.toml", "^robots = 12$", "robots = 13", r"suites/validation\.toml is not what"),
        # Of any plan
        ("plans/demo.toml", r'"\.XX\.\.\.\.XX\."', '"XXX....XX."', "suite 'demo'.*'demo'.*is not the one"),
        (
            "plans/demo.toml",
            r'"\.\.\.\.\.\.\.\.\.\."',
            '".#XX......"',
            "^map 'demo': .*row 0, column 2 touches no aisle",
        ),
        ("plans/demo.toml", r'"\.\.\.\.\.\.\.\.\.\."', '"..."', "^map 'demo': rows of different length"),
        ("plans/demo.toml", "^rows", "row", "(?s)'demo'.*rows"),
        ("plans/demo.toml", "^rows = ", "rows ", r"demo\.toml"),
        # Of any suite
        ("suites/demo.toml", '^split = "demo"$', 'split = "party"', "(?s)'demo'.*split"),
        ("suites/demo.toml", r'^maps = \["demo"\]$', 'maps = ["dome"]', "'dome' is not one of the plans"),
        (
            "suites/demo.toml",
            "^first_env = 4_000_000",
            "first_env = 3_999_999",
            "suite 'demo'.*from 3,999,999.*4,000,000",
        ),
        (
            "suites/demo.toml",
            "^first_env = 4_000_000",
            "first_env = 4_999_997",
            "suite 'demo'.*to 5,000,000.*4,999,999",
        ),
        ("suites/demo.toml", "^robots = 2$", "robots = 7", "suite 'demo'.*9 shelves, and it has 8"),
    ],
)
def test_what_is_wrong_is_said(copy: Path, file: str, pattern: str, new: str, reason: str) -> None:
    change(copy / file, pattern, new)
    found = list(problems())
    assert any(re.search(reason, problem) for problem in found), found


@pytest.mark.parametrize(("home", "stations"), [("test-family", 2), ("test-family", 4), ("validation", 2)])
def test_what_measures_cannot_be_trained_on(copy: Path, home: str, stations: int) -> None:
    """Not even in a mirror and with other stations: it has another fingerprint, and it is the same plan."""
    rows = [row[::-1] for row in catalogue.load_map(f"{home}-000").rows]
    rows[-1] = ("G" * stations).ljust(len(rows[-1]), ".")
    (copy / "plans" / "mirror.toml").write_text(f"rows = {rows}\n")
    mirror = catalogue.load_map("mirror")
    add_suite(
        copy,
        "more",
        "train-one",
        maps='["mirror"]',
        fingerprints=f'["{mirror.fingerprint}"]',
        seed="70",
        demand_seed="70",
    )
    found = [problem for problem in problems() if "'mirror' of the train suite 'more'" in problem]
    assert any(f"'{home}-000' of the {home.removesuffix('-family')} suite" in problem for problem in found), found


@pytest.mark.parametrize("like", ["train-one", "tune-tiny-4", "rware-tiny-4", "scale-04"])
def test_a_reserved_group_is_neither_trained_on_nor_used_to_decide(copy: Path, like: str) -> None:
    (copy / "plans" / "mine.toml").write_text("columns = 3\nheights = [3, 3, 3]\n")
    mine = catalogue.load_map("mine")
    add_suite(copy, "more", like, maps='["mine"]', fingerprints=f'["{mine.fingerprint}"]', seed="70", demand_seed="70")
    refused = [problem for problem in problems() if re.search("suite 'more'.*'mine'.*3 columns and 3 rows", problem)]
    assert len(refused) == (like in {"train-one", "tune-tiny-4"})  # the other two only measure


@pytest.mark.parametrize(
    ("changes", "wrong"),
    [
        ({"first_env": "2004079"}, 1),  # one scenario of `faults`, the last one
        ({"first_env": "2004080"}, 0),
        ({"first_env": "2004000", "seed": "1", "demand_seed": "1"}, 0),
        ({"first_env": "2004000", "seed": "1"}, 1),
    ],
)
def test_two_suites_do_not_share_scenarios(copy: Path, changes: dict[str, str], wrong: int) -> None:
    add_suite(copy, "more", "faults", **changes)
    assert len([problem for problem in problems() if "'faults' and 'more' share draws" in problem]) == wrong


def test_a_plan_that_nobody_can_read_does_not_hide_the_rest(copy: Path) -> None:
    (copy / "plans" / "demo.toml").write_text("columns = 1\n")
    change(copy / "suites" / "faults.toml", "^robots = 12$", "robots = 60")
    found = "\n".join(problems())
    assert re.search("(?s)plan 'demo': .*columns", found)
    assert "suite 'demo': 'demo' is not one of the plans that can be read" in found
    assert re.search("suite 'faults': map .* need 72 shelves", found)
    assert "at least one map" not in found  # what the simulator says of `demo`, now that it has none


def test_a_file_that_nobody_can_parse_is_said_once(copy: Path) -> None:
    """And not once for every plan that nobody has found because of it."""
    (copy / "plans" / "mine.toml").write_text("columns = \n")
    (problem,) = problems()
    assert problem.startswith("plans/mine.toml: ")


@pytest.mark.parametrize("name", ["../../x", "my plan", "\\u001b[2J", "Demo", "-a", "a/b", ".."])
def test_a_name_that_is_not_good_for_a_file_is_refused(copy: Path, name: str) -> None:
    """Whoever keeps a result by plan writes in a file that is called so."""
    (copy / "plans" / "mine.toml").write_text(f'"{name}" = {{ rows = ["X.G"] }}\n')
    (problem,) = problems()
    assert re.search("^plan .* is not a name for a file: use lowercase letters, digits and dashes", problem)
    assert problem.isprintable()


def test_neither_is_that_of_a_suite(copy: Path) -> None:
    (copy / "suites" / "demo.toml").rename(copy / "suites" / "my demo.toml")
    (problem,) = problems()
    assert problem.startswith("suite 'my demo' is not a name")


def test_the_order_says_what_is_wrong_and_how_much_it_has_looked_at(
    copy: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["maps", "check"]) == 0
    assert re.search(r"\d+ plans and \d+ suites", capsys.readouterr().out)
    change(copy / "suites" / "demo.toml", "^robots = 2$", "robots = 7")
    assert main(["maps", "check"]) == 1
    output = capsys.readouterr()
    assert "suite 'demo'" in output.err
