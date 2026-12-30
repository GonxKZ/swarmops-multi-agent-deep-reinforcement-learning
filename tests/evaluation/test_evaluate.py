"""`swarmops evaluate`, from the command line to the files that it leaves."""

import gzip
import json
import re
from pathlib import Path, PurePosixPath, PureWindowsPath

import pytest
from evaluation.tables import without_times
from pydantic import JsonValue

from swarmops.cli.main import main
from swarmops.contracts.config import Component
from swarmops.contracts.evaluation import EpisodeRow, Suite
from swarmops.evaluation import hypotheses
from swarmops.evaluation.match import Match
from swarmops.evaluation.rows import ENVIRONMENT, EPISODES, Evaluation, read


def evaluate(folder: Path, *words: str, suite: str = "small", controller: str = "uncoordinated") -> int:
    chosen = ["--controller", controller] if controller else []
    return main(["evaluate", "--suite", suite, *chosen, "--output", str(folder), *words])


def environment(folder: Path) -> Evaluation:
    return Evaluation.model_validate_json((folder / ENVIRONMENT).read_bytes())


@pytest.mark.slow
def test_the_demo_gives_the_same_rows_however_it_is_played(tmp_path: Path) -> None:
    every = {
        "alone": ["--batch", "1", "--threads", "1"],
        "alone-4": ["--batch", "1", "--threads", "4"],
        "together": ["--threads", "1"],
        "together-4": ["--threads", "4"],
    }
    for name, words in every.items():
        assert evaluate(tmp_path / name, *words, suite="demo") == 0
    whole = read(tmp_path / "together" / EPISODES)
    assert [row.scenario.env for row in whole] == [4_000_000, 4_000_001, 4_000_002, 4_000_003]
    assert sum(row.metrics["deliveries"] for row in whole) > 0
    assert "decision_ms_median" in read(tmp_path / "alone" / EPISODES)[0].metrics
    for name in every:
        assert without_times(read(tmp_path / name / EPISODES)) == whole


def test_it_shows_the_means_and_says_where_it_has_left_the_rows(
    suite: Suite, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert evaluate(tmp_path / "out") == 0
    shown, rows = capsys.readouterr().out, read(tmp_path / "out" / EPISODES)
    assert len(rows) == 6
    mean = sum(row.metrics["cells_moved"] for row in rows) / 6
    assert re.search(rf"cells_moved +{mean:.6g} ", shown)
    assert f"suite {suite.name}" in shown
    assert str(tmp_path / "out") in shown


def test_a_metric_that_some_episodes_do_not_have_says_how_many_do(
    suite: Suite, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert evaluate(tmp_path) == 0
    shown, rows = capsys.readouterr().out, read(tmp_path / EPISODES)
    delivered = sum("order_wait_mean" in row.metrics for row in rows)
    assert 0 < delivered < len(rows) == suite.episodes_per_map * len(suite.maps)
    assert re.search(rf"order_wait_mean .* {delivered} of 6", shown)


def test_next_to_the_rows_it_says_where_they_come_from(suite: Suite, tmp_path: Path) -> None:
    assert evaluate(tmp_path, "--batch", "4", "--threads", "2") == 0
    here, rows = environment(tmp_path), read(tmp_path / EPISODES)
    assert (here.suite, here.batch, here.threads) == (suite, 4, 2)
    assert (here.players, here.weights, here.hypotheses) == (rows[0].players, None, None)
    assert here.seconds > 0
    assert here.rules_version >= 1
    assert here.versions["numpy"]


@pytest.mark.usefixtures("suite")
def test_the_commit_is_that_of_the_code_that_has_played(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Somebody may change the code while a long evaluation lasts."""
    commits, play = ["before"], Match.play

    def play_for_long(match: Match) -> list[EpisodeRow]:
        commits.append("after")
        return play(match)

    monkeypatch.setattr("swarmops.provenance._code", lambda: (commits[-1], False))
    monkeypatch.setattr(Match, "play", play_for_long)
    assert evaluate(tmp_path) == 0
    assert environment(tmp_path).commit == "before"


# --- who plays --------------------------------------------------------------------------------------------------------


def test_the_players_can_come_in_a_file(suite: Suite, tmp_path: Path) -> None:
    del suite
    (tmp_path / "players.toml").write_text(
        '[simulator]\nname = "ghost"\n[dispatcher]\nname = "nearest"\n[controller]\nname = "uncoordinated"\n'
    )
    assert evaluate(tmp_path / "file", "--players", str(tmp_path / "players.toml"), controller="") == 0
    assert evaluate(tmp_path / "words", "--simulator", "ghost", "--dispatcher", "nearest") == 0
    assert (tmp_path / "file" / EPISODES).read_bytes() == (tmp_path / "words" / EPISODES).read_bytes()
    assert environment(tmp_path / "file").players.simulator == Component(name="ghost")


@pytest.mark.usefixtures("suite")
@pytest.mark.parametrize("role", ["--controller", "--dispatcher", "--simulator"])
def test_a_file_names_the_three_of_them(role: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert evaluate(tmp_path, "--players", "players.toml", role, "nearest", controller="") == 1
    assert "--players" in capsys.readouterr().err


@pytest.mark.usefixtures("suite")
def test_somebody_has_to_move_the_robots(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert evaluate(tmp_path, controller="") == 1
    assert "--controller" in capsys.readouterr().err


@pytest.mark.usefixtures("suite")
@pytest.mark.parametrize(
    ("text", "reason"),
    [
        (None, "players.toml"),
        ('[simulator]\nname = "ghost"', "(?s)players.toml.*dispatcher.*controller"),
        ("[simulator", "players.toml"),
        ("\xff", "players.toml"),
    ],
    ids=["missing", "incomplete", "cut", "other thing"],
)
def test_a_wrong_file_of_players_says_what_is_wrong(
    text: str | None, reason: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    if text is not None:
        (tmp_path / "players.toml").write_text(text, encoding="latin-1")
    assert evaluate(tmp_path / "out", "--players", str(tmp_path / "players.toml"), controller="") == 1
    assert re.search(reason, capsys.readouterr().err)
    assert not (tmp_path / "out").exists()


# --- where it is written ----------------------------------------------------------------------------------------------


@pytest.mark.usefixtures("suite")
def test_the_runs_have_a_place(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SWARMOPS_RUNS", raising=False)
    order = ["evaluate", "--suite", "small", "--controller", "uncoordinated"]
    assert main(order) == 0
    assert (tmp_path / "runs" / "evaluations" / "small" / "uncoordinated" / EPISODES).exists()
    monkeypatch.setenv("SWARMOPS_RUNS", str(tmp_path / "elsewhere"))
    assert main(order) == 0
    assert (tmp_path / "elsewhere" / "evaluations" / "small" / "uncoordinated" / ENVIRONMENT).exists()


@pytest.mark.usefixtures("suite")
def test_it_only_replaces_the_result_of_the_same_match(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert evaluate(tmp_path) == 0
    before = (tmp_path / EPISODES).read_bytes()
    assert evaluate(tmp_path, "--threads", "2") == 0  # the same one, played in another way
    assert (tmp_path / EPISODES).read_bytes() == before
    assert environment(tmp_path).threads == 2
    for other in (["--simulator", "ghost"], ["--final"]):
        suite = "kept" if other == ["--final"] else "small"
        capsys.readouterr()
        assert evaluate(tmp_path, *other, suite=suite) == 1
        assert (tmp_path / EPISODES).read_bytes() == before


def leaves(value: JsonValue) -> list[str]:
    """Every text of a file, keys included."""
    if isinstance(value, dict):
        return [text for key, inside in value.items() for text in [key, *leaves(inside)]]
    if isinstance(value, list):
        return [text for inside in value for text in leaves(inside)]
    return [value] if isinstance(value, str) else []


def absolute(text: str) -> bool:
    words = re.split(r"[\s=:;,\"']+", text)
    return any(PurePosixPath(word).is_absolute() or PureWindowsPath(word).is_absolute() for word in words)


@pytest.mark.usefixtures("suite")
def test_no_file_says_a_path_of_this_computer(trained: Component, tmp_path: Path) -> None:
    """The option of this controller is one, and there are more: the compiler, the libraries, the folder itself."""
    path = trained.options["path"]
    assert absolute(f"--prefix={path}")
    assert absolute(f"it is in {path}, or so")
    assert evaluate(tmp_path / "out", controller=f"trained:path={path}") == 0
    assert environment(tmp_path / "out").weights
    written = {file.name: file.read_bytes() for file in (tmp_path / "out").iterdir()}
    assert written.keys() == {EPISODES, ENVIRONMENT}
    lines = [written[ENVIRONMENT], *gzip.decompress(written[EPISODES]).splitlines()]
    texts = [text for line in lines for text in leaves(json.loads(line))]
    assert "trained" in texts
    assert [text for text in texts if absolute(text)] == []
    assert not any(place in line for line in lines for place in (str(tmp_path).encode(), str(Path.home()).encode()))


# --- the test suites --------------------------------------------------------------------------------------------------


@pytest.mark.usefixtures("suite")
def test_a_test_suite_is_only_opened_on_purpose(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert evaluate(tmp_path / "out", suite="kept") == 1
    assert "final" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


@pytest.mark.usefixtures("suite")
def test_whoever_opens_it_says_which_hypotheses_and_which_network(
    trained: Component, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(hypotheses, "commit", lambda: "0123abcd")
    controller = f"trained:path={trained.options['path']}"
    assert evaluate(tmp_path, "--final", suite="kept", controller=controller) == 0
    here = environment(tmp_path)
    assert here.hypotheses == "0123abcd"
    assert here.weights
    assert here.weights.commit == "c3"


@pytest.mark.usefixtures("suite")
def test_without_hypotheses_it_stays_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(hypotheses, "__file__", str(tmp_path / "hypotheses.py"))
    assert evaluate(tmp_path / "out", "--final", suite="kept") == 1
    assert "hipotesis.md" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
