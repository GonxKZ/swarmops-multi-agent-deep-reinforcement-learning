"""How long the orders wait."""

import pytest
from evaluation.scenes import measure, scene

STILL = [[(0, 2)]] * 41  # one robot, forty steps


def test_the_wait_of_the_orders() -> None:
    orders = [[0, 0, 10, 0], [1, 0, 14, 0], [0, 10, 40, 0], [1, 14, -1, -1]]  # they waited 10, 14 and 30 steps
    assert measure("orders", scene(["XX..G"], STILL, orders=orders)) == pytest.approx(
        {
            "order_wait_mean": 18,
            "order_wait_median": 14,
            "order_wait_p95": 28.4,  # nine tenths of the way from 14 to 30
            "order_wait_max": 30,
            "orders_open_mean": 2,  # 10 + 14 + 30 + 26 steps open, out of 40
            "orders_left_open": 1,
        }
    )


def test_an_order_that_nobody_serves_is_the_slowest() -> None:
    values = measure("orders", scene(["XX..G"], STILL, orders=[[0, 20, 25, 0], [1, 3, -1, -1]]))
    assert values["order_wait_max"] == 37
    assert values["order_wait_mean"] == values["order_wait_p95"] == 5


def test_nothing_delivered() -> None:
    trace = scene(["XX..G"], STILL, orders=[[0, 0, -1, -1], [1, 0, -1, -1]])
    assert measure("orders", trace) == {"order_wait_max": 40, "orders_open_mean": 2, "orders_left_open": 2}


def test_an_episode_without_orders() -> None:
    assert measure("orders", scene(["XX..G"], STILL)) == {"orders_open_mean": 0, "orders_left_open": 0}


def test_only_an_open_loop_turns_orders_away() -> None:
    open_loop = {"arrivals_per_step": 0.5}
    assert measure("orders", scene(["XX..G"], STILL, rejected=3, rules=open_loop))["orders_rejected"] == 3
    assert measure("orders", scene(["XX..G"], STILL, rules=open_loop))["orders_rejected"] == 0
