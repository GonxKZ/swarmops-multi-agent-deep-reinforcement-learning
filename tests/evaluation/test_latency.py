"""How long the controller takes to decide."""

import numpy as np
import pytest
from evaluation.scenes import measure, scene


def test_the_usual_time_and_the_worst_ones() -> None:
    trace = scene(["XX..G"], [[(0, 1)]] * 102, decision_ms=np.arange(1, 102)[::-1])
    assert measure("latency", trace) == {
        "decision_ms_median": 51,
        "decision_ms_p99": pytest.approx(100),
        "decision_ms_max": 101,
    }


def test_a_single_decision() -> None:
    values = measure("latency", scene(["XX..G"], [[(0, 1)]] * 2, decision_ms=[2.5]))
    assert set(values.values()) == {2.5}
