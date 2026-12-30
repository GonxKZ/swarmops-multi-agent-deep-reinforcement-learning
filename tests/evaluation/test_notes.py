"""What the controller has counted."""

from evaluation.scenes import measure, scene


def test_the_notes_of_the_controller_go_with_the_rest() -> None:
    notes = {"nodes": 1200, "failed_plans": 0}
    assert measure("notes", scene(["XX..G"], [[(0, 1)]] * 2, notes=notes)) == notes


def test_a_controller_without_notes() -> None:
    assert measure("notes", scene(["XX..G"], [[(0, 1)]] * 2)) == {}
