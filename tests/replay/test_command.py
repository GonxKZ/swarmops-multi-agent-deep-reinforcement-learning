"""`swarmops replay`, as somebody would type it."""

import gzip
from pathlib import Path

import pytest

from swarmops.cli.commands import replay as command
from swarmops.cli.main import main
from swarmops.contracts.config import Component, Strict
from swarmops.contracts.control import Controller, Weights
from swarmops.contracts.evaluation import EpisodeRow, Players, Scenario, Suite
from swarmops.contracts.grid import Event
from swarmops.contracts.replay import Replay
from swarmops.controllers import CONTROLLERS
from swarmops.maps.catalogue import load_suite
from swarmops.registry import Registry
from swarmops.replay.columns import values
from swarmops.replay.files import read, write


@pytest.fixture(scope="module")
def recorded(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("recorded") / "episode.swarm.json.gz"
    assert main(["replay", "record", "--suite", "demo", "--scenario", "2", "--output", str(path)]) == 0
    return path


@pytest.fixture(scope="module")
def replay(recorded: Path) -> Replay:
    return read(recorded)


@pytest.fixture(scope="module")
def row(replay: Replay) -> EpisodeRow:
    """What `swarmops evaluate` would have written about that episode."""
    events = values("events", replay.columns.events, replay.robots, replay.steps)
    recipe, suite = replay.recipe, load_suite("demo")
    return EpisodeRow(
        scenario=Scenario(
            suite="demo",
            split="demo",
            map=replay.floor.name,
            map_fingerprint=replay.floor.sha256,
            seed=recipe.seed,
            demand_seed=recipe.demand_seed,
            env=recipe.env,
            episode=0,
        ),
        players=replay.author.players,
        rules_fingerprint=suite.rules.fingerprint(),
        metrics={"deliveries": float((events & Event.DELIVERED != 0).sum())},
    )


def results(path: Path, *rows: EpisodeRow) -> str:
    path.write_bytes(gzip.compress(b"".join(row.model_dump_json().encode() + b"\n" for row in rows)))
    return str(path)


def other(row: EpisodeRow, env: int, more: int) -> EpisodeRow:
    """An episode of another warehouse that delivered more, or less."""
    return row.model_copy(
        update={
            "scenario": row.scenario.model_copy(update={"env": env}),
            "metrics": {"deliveries": row.metrics["deliveries"] + more},
        }
    )


# --- record -----------------------------------------------------------------------------------------------------------


def test_the_file_says_who_played_what(replay: Replay) -> None:
    suite = load_suite("demo")
    assert replay.recipe.env == suite.first_env + 2
    assert replay.recipe.rules == suite.rules
    assert replay.floor.sha256 == suite.fingerprints[0]
    assert replay.author.players == Players(
        simulator=Component(name="reference"),
        dispatcher=Component(name="nearest"),
        controller=Component(name="uncoordinated"),
    )
    assert replay.author.level == 4
    assert replay.author.weights is None


def test_the_rule_takes_the_episode_out_of_a_file_of_results(
    recorded: Path, row: EpisodeRow, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first = load_suite("demo").first_env
    rows = results(tmp_path / "episodes.jsonl.gz", other(row, first, -1), other(row, first + 1, 1), row)
    path = tmp_path / "median.swarm.json.gz"
    assert main(["replay", "record", "--rows", rows, "--pick", "median", "--output", str(path)]) == 0
    assert path.read_bytes() == recorded.read_bytes()
    assert "median" in capsys.readouterr().out


def test_an_episode_that_is_not_the_one_of_the_row_is_not_recorded(
    row: EpisodeRow, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Somebody has changed the program, or the row, since the results were written."""
    path, rows = tmp_path / "best.swarm.json.gz", tmp_path / "episodes.jsonl.gz"
    scenario = row.scenario
    for wrong, message in (
        (other(row, scenario.env, 5), "deliver"),
        (row.model_copy(update={"rules_fingerprint": "0"}), "rules"),
        (row.model_copy(update={"scenario": scenario.model_copy(update={"seed": 99})}), "scenario"),
        (row.model_copy(update={"scenario": scenario.model_copy(update={"env": 7})}), "scenarios"),
        (row.model_copy(update={"scenario": scenario.model_copy(update={"suite": "gone"})}), "'gone'"),
    ):
        order = ["replay", "record", "--rows", results(rows, wrong), "--pick", "best", "--output", str(path)]
        assert main(order) == 1
        assert message in capsys.readouterr().err
        assert not path.exists()


def test_the_players_are_those_of_the_row(row: EpisodeRow, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rows = results(tmp_path / "episodes.jsonl.gz", row)
    order = ["replay", "record", "--rows", rows, "--output", str(tmp_path / "x.swarm.json.gz")]
    assert main([*order, "--simulator", "ghost"]) == 1
    assert "another simulator" in capsys.readouterr().err


class Kept(Strict):
    """Options of a policy. No row says the path: it would be that of another computer."""

    path: Path
    rule: str = "greedy"


def test_a_policy_is_found_with_controller_and_has_to_be_the_same(
    row: EpisodeRow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    weights = Weights(sha256="ab" * 32, run="run", training_seed=3, decisions=1, commit="0")
    policies: Registry[Controller] = Registry("swarmops.controllers")

    @policies.add("policy", Kept)
    def build(options: Kept) -> Controller:
        controller = CONTROLLERS.build(Component(name="uncoordinated"))
        read_from = weights if options.path == Path("here") else weights.model_copy(update={"training_seed": 4})
        monkeypatch.setattr(controller, "weights", read_from, raising=False)
        return controller

    monkeypatch.setattr(command, "CONTROLLERS", policies)
    policy = row.players.model_copy(update={"controller": Component(name="policy", options={"rule": "greedy"})})
    rows = results(tmp_path / "x.jsonl.gz", row.model_copy(update={"players": policy, "weights": weights}))
    path = tmp_path / "x.swarm.json.gz"
    order = ["replay", "record", "--rows", rows, "--output", str(path)]
    for more, message in (
        ([], "--controller"),
        (["--controller", "policy:path=here,rule=sample"], "another controller"),
        (["--controller", "policy:path=there"], "weights"),
    ):
        assert main([*order, *more]) == 1
        assert message in capsys.readouterr().err
    assert main([*order, "--controller", "policy:path=here"]) == 0
    author = read(path).author
    assert author.weights == weights
    assert author.players == policy  # and no path


def test_a_test_suite_is_only_opened_on_purpose(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def closed(name: str) -> Suite:
        suite = load_suite(name)
        short = suite.rules.model_copy(update={"episode_steps": 5})
        return suite.model_copy(update={"split": "test", "rules": short})

    monkeypatch.setattr(command, "load_suite", closed)
    order = ["replay", "record", "--suite", "demo", "--output", str(tmp_path / "x.swarm.json.gz")]
    assert main(order) == 1
    assert "final" in capsys.readouterr().err
    assert main([*order, "--final"]) == 0


@pytest.mark.parametrize(
    "wrong",
    [
        [],
        ["dance"],
        ["record", "--output", "x"],
        ["record", "--suite", "demo"],
        ["record", "--suite", "demo", "--rows", "x", "--output", "x"],
        ["record", "--rows", "x", "--pick", "nicest", "--output", "x"],
        ["record", "--rows", "x", "--scenario", "1", "--output", "x"],
        ["record", "--suite", "demo", "--pick", "best", "--output", "x"],
        ["verify"],
        ["bundle", "x"],
        ["bundle", "x", "y", "z", "--output", "x"],
    ],
)
def test_a_wrong_order_is_explained(wrong: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as end:
        main(["replay", *wrong])
    assert end.value.code == 2
    assert "usage: swarmops" in capsys.readouterr().err


# --- verify and bundle ------------------------------------------------------------------------------------------------


def test_verify_looks_at_every_file_and_says_where_they_part(
    recorded: Path, replay: Replay, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["replay", "verify", str(recorded)]) == 0
    assert "the same" in capsys.readouterr().out
    first, second = replay.recipe.actions
    step = second.index("3")  # it turns right, and now it is going to turn left
    turned = replay.recipe.model_copy(update={"actions": (first, f"{second[:step]}2{second[step + 1 :]}")})
    spoilt, missing = tmp_path / "spoilt.swarm.json.gz", tmp_path / "missing.swarm.json.gz"
    write(replay.model_copy(update={"recipe": turned}), spoilt)
    assert main(["replay", "verify", str(missing), str(spoilt), str(recorded)]) == 1
    output = capsys.readouterr()
    assert "missing.swarm.json.gz" in output.err
    assert f"since step {step + 1}:" in output.out
    assert "robot 1" in output.out
    assert "the same" in output.out


def test_bundle_makes_a_page(recorded: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    page = tmp_path / "page.html"
    assert main(["replay", "bundle", str(recorded), str(recorded), "--output", str(page)]) == 0
    text = page.read_text(encoding="utf-8")
    assert text.startswith("<!doctype html>")
    assert text.count('data-episode="episode.swarm.json.gz"') == 2
    assert str(page) in capsys.readouterr().out
    assert main(["replay", "bundle", str(recorded), "--output", str(tmp_path / "nowhere" / "page.html")]) == 1
    assert "nowhere" in capsys.readouterr().err
