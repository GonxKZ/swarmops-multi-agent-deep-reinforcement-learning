"""Two methods in the same scenarios."""

from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest
from evaluation.tables import rows

from swarmops.contracts.evaluation import EpisodeRow
from swarmops.evaluation.statistics.answers import Answer
from swarmops.evaluation.statistics.comparison import Method, collect, compare
from swarmops.evaluation.statistics.estimates import mean, paired, permutation, welch

# Three training seeds, with means of 16, 17.5 and 15.5.
SEEDS = [[10.0, 12, 20, 22], [11, 13, 21, 25], [9, 12, 19, 22]]


def method(values: Sequence[Sequence[float]], **changes: Any) -> Method:
    return collect(changes.get("name", "policy"), rows(values, **changes), "deliveries")


def test_the_rows_make_a_table_whatever_their_order() -> None:
    found = collect("mine", rows(SEEDS, seeds=[2, 0, 1])[::-1], "deliveries")
    assert found.values.tolist() == [SEEDS[1], SEEDS[2], SEEDS[0]]
    assert (found.name, found.seeds) == ("mine", (0, 1, 2))
    assert found.maps == ("a", "a", "b", "b")


@pytest.mark.parametrize(
    ("changed", "reason"),
    [
        (rows(SEEDS) + rows(SEEDS)[:1], "training seed 0 has played warehouse 0 twice"),
        (rows(SEEDS)[1:], "training seed 0 has not played warehouse 0"),
        (rows(SEEDS[:1]) + rows(SEEDS[:1], name="planner"), "several players"),
        (rows(SEEDS[:1]) + rows(SEEDS[1:2], seeds=[1], suite="other"), "several suites"),
        ([], "no episodes"),
    ],
    ids=["twice", "missing", "players", "suites", "nothing"],
)
def test_a_method_plays_every_scenario_once_with_each_seed(changed: list[EpisodeRow], reason: str) -> None:
    with pytest.raises(ValueError, match=f"mine: .*{reason}"):
        collect("mine", changed, "deliveries")


def test_two_checkpoints_of_a_seed_are_not_two_seeds() -> None:
    with pytest.raises(ValueError, match="training seed 0 has played with two different networks"):
        collect("mine", rows(SEEDS[:1]) + rows(SEEDS[1:2], seeds=[0], networks="later"), "deliveries")


def test_an_episode_may_not_have_what_is_compared() -> None:
    """Nobody waited for an order that nobody delivered. Leaving that episode out would favour whoever delivers less."""
    table = rows(SEEDS)
    table[3] = table[3].model_copy(update={"metrics": {"cells_moved": 3.0}})
    with pytest.raises(ValueError, match="deliveries is missing in 1 of 12 episodes"):
        collect("mine", table, "deliveries")
    with pytest.raises(ValueError, match="nobody has measured 'speeed', but there is: deliveries"):
        collect("mine", rows(SEEDS), "speeed")


# --- what varies from one run to another ------------------------------------------------------------------------------


def test_the_unit_of_a_policy_is_its_training_seed() -> None:
    assert method(SEEDS).units.tolist() == [16, 17.5, 15.5]
    assert (method(SEEDS).unit, method(SEEDS).place) == ("training seed", "map")


def test_the_unit_of_a_planner_is_the_map() -> None:
    """It always does the same in the same scenario, and the scenarios of a map look like each other."""
    planner = method([[10.0, 12, 20, 22]], name="planner", maps="aaab")
    assert (planner.units.tolist(), planner.unit, planner.place) == ([14, 22], "map", "map")
    planner = method([[10.0, 12, 20, 22]], name="planner", maps="aaaa")
    assert (planner.units.tolist(), planner.unit, planner.place) == ([10, 12, 20, 22], "scenario", "scenario")


# --- the difference ---------------------------------------------------------------------------------------------------

OTHER: list[list[float]] = [[20.0, 22, 30, 32], [21, 23, 31, 35], [19, 22, 29, 38]]


def test_two_policies_are_compared_seed_by_seed_only_if_the_networks_are_the_same() -> None:
    a, b = method(SEEDS), method(OTHER)
    pairs = method(OTHER, networks="policy")
    (apart,) = compare(a, [method(OTHER, networks="other")], margin=1)
    (together,) = compare(a, [pairs], margin=1)
    assert apart.difference == welch(b.units, a.units)
    assert apart.permutation == permutation(b.units, a.units)
    assert together.difference == paired(b.units, a.units)
    assert together.permutation == permutation(b.units, a.units, pairs=True)


def test_the_same_networks_are_drawn_together() -> None:
    """Used in another way, each of them gets three more wherever it plays: neither the seeds nor the maps matter."""
    more = [[value + 3 for value in line] for line in SEEDS]
    (found,) = compare(method(SEEDS), [method(more, networks="policy")], margin=1)
    assert found.anywhere == pytest.approx((3, 3))
    (found,) = compare(method(SEEDS), [method(more, networks="other")], margin=1)
    assert found.anywhere
    assert found.anywhere[0] < 2
    assert found.anywhere[1] > 4


def test_a_policy_against_a_planner() -> None:
    """In the same scenarios the planner would always get the same: what varies is the seed."""
    planner = method([[20.0, 22, 30, 32]], name="planner")
    (found,) = compare(planner, [method(SEEDS)], margin=1)
    assert found.difference == mean(method(SEEDS).units - 26)
    (other_way,) = compare(method(SEEDS), [planner], margin=1)
    assert other_way.difference.value == -found.difference.value
    assert other_way.difference.interval() == pytest.approx([-end for end in found.difference.interval()[::-1]])


def test_two_planners_are_compared_map_by_map() -> None:
    a, b = method([[10.0, 12, 20, 22]], name="planner"), method([[13.0, 15, 21, 25]], name="other")
    (found,) = compare(a, [b], margin=1)
    assert found.difference == paired(np.array([14.0, 23]), np.array([11.0, 21]))


# --- with other maps too ----------------------------------------------------------------------------------------------


def test_the_share_of_the_first_one() -> None:
    """In every map, whatever the seed, the second one gets half."""
    a, b = method([[10.0, 12, 20, 22]], name="planner"), method([[5.0, 6, 10, 11]] * 3)
    (found,) = compare(a, [b], margin=1)
    assert found.share == pytest.approx(0.5)
    assert found.share_anywhere == pytest.approx((0.5, 0.5))
    assert found.anywhere == pytest.approx((-21 / 2, -11 / 2))  # when it is always the best map, or always the worst


def test_the_maps_widen_the_interval_of_a_share() -> None:
    a = method([[10.0, 12, 20, 22]], name="planner")
    steady = method([[8.0, 9, 10, 10], [8.1, 9, 10, 10], [8, 9.1, 10, 10]])  # good in one map and bad in the other
    (found,) = compare(a, [steady], margin=1)
    assert found.share == pytest.approx(steady.units.mean() / 16)
    assert found.share_anywhere
    low, high = found.share_anywhere
    assert low < 0.55
    assert high > 0.75


def test_a_single_seed_says_nothing_about_other_seeds() -> None:
    """Drawing it again and again gives the same, and that is not to be sure."""
    a = method([[10.0, 12, 20, 22]], name="planner")
    (found,) = compare(a, [method(SEEDS[:1])], margin=1)
    assert (found.anywhere, found.share_anywhere) == (None, None)
    assert found.share == 1
    (planners,) = compare(a, [method(SEEDS[:1], name="other")], margin=1)  # but nobody has trained these ones
    assert planners.anywhere == (0, 0)


@pytest.mark.parametrize("first", [[[0.0, 0, 0, 0]], [[-1.0, 1, 3, 4]]])
def test_there_is_no_share_of_nothing(first: list[list[float]]) -> None:
    (found,) = compare(method(first, name="planner"), [method(SEEDS)], margin=1)
    assert (found.share, found.share_anywhere) == (None, None)


# --- the answer -------------------------------------------------------------------------------------------------------


def test_the_answers() -> None:
    a = method([[10.0, 12, 20, 22]], name="planner")
    others = [method([[value + extra for value in line] for line in SEEDS], name="policy") for extra in (30, 0, 7)]
    found = compare(a, others, margin=5)
    assert [one.answer for one in found] == [Answer.DIFFERENT, Answer.EQUIVALENT, Answer.UNKNOWN]


def test_several_comparisons_share_the_error() -> None:
    """What would be a difference on its own is not one any more when it is the best of three."""
    a = method([[10.0, 12, 20, 22]], name="planner")
    others = [method([[value + extra for value in line] for line in SEEDS]) for extra in (3, 0, 0)]
    (alone,), together = compare(a, others[:1], margin=0.5), compare(a, others, margin=0.5)
    assert (alone.answer, alone.p, alone.alpha) == (Answer.DIFFERENT, alone.difference.p, 0.05)
    assert (together[0].answer, together[0].p) == (Answer.UNKNOWN, 3 * alone.p)
    assert [one.alpha for one in together] == [0.05 / 3] * 3
    assert alone.anywhere == pytest.approx((2.5, 4.5))
    assert together[0].anywhere == pytest.approx((2.5, 5))  # the best seed three times, in its best map: one in 108


def test_a_clear_difference_leaves_no_more_error_for_the_others() -> None:
    """It does in Holm's steps, which only ask whether there is any difference: here it would be to say that a method is
    equivalent more often than it is true."""
    a = method([[10.0, 12, 20, 22]], name="planner")
    others = [method([[value + extra for value in line] for line in SEEDS]) for extra in (30, 40, 2)]
    found = compare(a, others, margin=5)
    assert found[2].p == found[2].difference.p  # the other two have already gone
    assert [one.alpha for one in found] == [0.05 / 3] * 3
    assert found[2].answer is Answer.UNKNOWN
    assert compare(a, others[2:], margin=5)[0].answer is Answer.EQUIVALENT  # on its own it can take all of it


# --- the scenarios have to be the same --------------------------------------------------------------------------------


def test_other_scenarios_say_nothing() -> None:
    short = collect("short", rows([line[:3] for line in SEEDS]), "deliveries")
    with pytest.raises(ValueError, match=r"policy and short.*: 1 are only in the first one and 0 only in the second"):
        compare(method(SEEDS), [short], margin=1)
    changed = [
        rows(SEEDS, seed=9),
        rows(SEEDS, demand_seed=9),
        rows(SEEDS, map_fingerprint="g"),
        rows(SEEDS, episode=1),
    ]
    for other in changed:
        with pytest.raises(ValueError, match="4 are only in the first one and 4 only in the second"):
            compare(method(SEEDS), [collect("other", other, "deliveries")], margin=1)


def test_other_rules_are_another_game() -> None:
    changed = [row.model_copy(update={"rules_fingerprint": "e5"}) for row in rows(SEEDS)]
    with pytest.raises(ValueError, match="with other rules"):
        compare(method(SEEDS), [collect("other", changed, "deliveries")], margin=1)
    with pytest.raises(ValueError, match="several sets of rules"):
        collect("other", rows(SEEDS)[:4] + changed[4:], "deliveries")
