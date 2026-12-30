import re

import pytest

from swarmops.cli.main import main


@pytest.mark.slow
def test_it_plays_measures_and_repeats(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["demo"]) == 0
    text = capsys.readouterr().out
    assert re.search(r"deliveries +\d+", text)
    assert re.search(r"orders_per_hour +\d", text)
    assert "the same" in text


@pytest.mark.slow
def test_it_can_try_other_components(capsys: pytest.CaptureFixture[str]) -> None:
    """Robots that go through each other never get stuck, so they deliver more."""
    delivered: list[int] = []
    for simulator in ("reference", "ghost"):
        assert main(["demo", "--simulator", simulator]) == 0
        found = re.search(r"deliveries +(\d+)", capsys.readouterr().out)
        assert found
        delivered.append(int(found[1]))
    assert delivered[0] < delivered[1]
