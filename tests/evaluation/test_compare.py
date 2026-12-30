"""`swarmops compare`: what it says of the rows that it is given."""

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from evaluation.tables import rows

from swarmops.cli.main import main
from swarmops.evaluation.rows import EPISODES, write

PLANNER = [[10.0, 12, 20, 22]]
SEEDS = [[10.0, 12, 20, 22], [11, 13, 21, 25], [9, 12, 19, 22]]


def save(folder: Path, values: Sequence[Sequence[float]], **changes: Any) -> str:
    """What `evaluate` would have left there."""
    folder.mkdir()
    write(folder / EPISODES, rows(values, **changes))
    return str(folder)


@pytest.fixture
def planner(tmp_path: Path) -> str:
    return save(tmp_path / "planner", PLANNER, name="planner")


def compare(capsys: pytest.CaptureFixture[str], *words: str) -> str:
    assert main(["compare", *words]) == 0
    return capsys.readouterr().out


def test_what_it_says_of_each_method(planner: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The means of the seeds are 16, 17.5 and 15.5: sd 1.04083, and t(2) = 4.30265 at 95 %."""
    shown = compare(capsys, planner, save(tmp_path / "policy", SEEDS))
    assert re.search(r"^A +16 +7\.07107 +from -47\.531 to 79\.531, 2 maps", shown, re.MULTILINE)
    assert re.search(r"^B +16\.3333 +1\.04083 +from 13\.7478 to 18\.9189, 3 training seeds", shown, re.MULTILINE)
    assert re.search(r"0: 16, 1: 17\.5, 2: 15\.5", shown)
    assert "deliveries" in shown
    assert "4 scenarios" in shown


def test_what_it_says_of_their_difference(planner: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """0.3333 more, with an error of 0.600925: t = 0.5547, and p = 0.6349."""
    shown = compare(capsys, planner, save(tmp_path / "policy", SEEDS))
    assert "B - A: 0.333333" in shown
    assert "with other training seeds, from -2.25224 to 2.91891 (95 %)" in shown
    assert re.search(r"and with other maps too, from -?[\d.]+ to [\d.]+", shown)
    assert re.search(r"B / A: 1\.02083, from [\d.]+ to [\d.]+", shown)
    assert "p = 0.6349" in shown


def test_two_planners_have_no_training_seeds(planner: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    shown = compare(capsys, planner, save(tmp_path / "other", [[11.0, 14, 21, 25]], name="other"))
    assert "with other maps, from" in shown
    assert "with other maps too" not in shown  # it would be the same question again
    assert "training" not in shown
    alone = save(tmp_path / "alone", PLANNER, name="planner", maps="aaaa")
    assert "with other scenarios, from" in compare(capsys, alone, alone)


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ((9, "10%"), "different"),
        ((0, "20%"), "equivalent"),
        ((3, "10%"), "not enough data"),  # there is a difference, and nobody knows if it matters
        ((0, "1.6"), "not enough data"),
    ],
)
def test_the_answer(
    planner: str, tmp_path: Path, case: tuple[float, str], expected: str, capsys: pytest.CaptureFixture[str]
) -> None:
    extra, margin = case
    other = save(tmp_path / "policy", [[value + extra for value in line] for line in SEEDS])
    shown = compare(capsys, planner, other, "--margin", margin)
    assert re.findall(r"answer: ([a-z ]+)", shown) == [expected]


def test_the_margin_can_be_a_share_of_another_method(
    planner: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The study takes 10 % of what its planner gets, also when it compares two policies."""
    one, other = save(tmp_path / "one", SEEDS), save(tmp_path / "other", SEEDS, networks="other")
    assert "margin of 1.63333, 10 % of the mean of A" in compare(capsys, one, other)
    assert f"margin of 1.6, 10 % of the mean of {planner}" in compare(capsys, one, other, "--margin-of", planner)
    assert "margin of 8, 50 %" in compare(capsys, one, other, "--margin-of", planner, "--margin", "50%")
    assert "margin of 0.5\n" in compare(capsys, one, other, "--margin", "0.5")


def test_several_methods_against_the_first_one(
    planner: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    others = [save(tmp_path / name, SEEDS, networks=name) for name in ("b", "c", "d")]
    shown = compare(capsys, planner, *others)
    assert [f"{letter} - A: " in shown for letter in "BCD"] == [True] * 3
    assert "corrected for 3 comparisons" in shown
    intervals = [line for line in shown.splitlines() if re.search(r"with other|/ A:", line)]
    assert len(intervals) == 9
    assert all(line.endswith(" (98.33 %)") for line in intervals)  # one third of the errors for each one


def test_a_file_can_be_given_by_its_own_name(planner: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    other = Path(save(tmp_path / "policy", SEEDS)) / EPISODES
    assert compare(capsys, planner, str(other)).replace(f"/{EPISODES}", "") == compare(
        capsys, planner, str(other.parent)
    )


def test_it_refuses_to_compare_other_scenarios(
    planner: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    other = save(tmp_path / "policy", [line[:3] for line in SEEDS])
    assert main(["compare", planner, other]) == 1
    out, err = capsys.readouterr()
    assert not out
    assert "have not played the same scenarios" in err


def test_whoever_gives_the_margin_has_played_them_too(
    planner: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    other = save(tmp_path / "other", [[1.0, 2, 3]], name="planner")
    assert main(["compare", planner, planner, "--margin-of", other]) == 1
    assert "have not played the same scenarios" in capsys.readouterr().err


@pytest.mark.parametrize("margin", ["0", "-1", "nan", "inf", "much", "0%", "%", ""])
def test_a_margin_is_a_positive_number(planner: str, margin: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["compare", planner, planner, f"--margin={margin}"])
    assert "--margin" in capsys.readouterr().err


def test_there_is_no_share_of_nothing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    nothing = save(tmp_path / "nothing", [[0.0, 0, 0, 0]], name="planner")
    other = save(tmp_path / "policy", SEEDS)
    assert main(["compare", nothing, other]) == 1
    assert "--margin" in capsys.readouterr().err
    assert "B / A" not in compare(capsys, nothing, other, "--margin", "2")


def test_one_seed_is_not_enough(planner: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    shown = compare(capsys, planner, save(tmp_path / "policy", SEEDS[:1]))
    assert "answer: not enough data" in shown
    assert re.search(r"^B +16 +- +from -inf to inf, 1 training seed$", shown, re.MULTILINE)
    assert "with other maps" not in shown
