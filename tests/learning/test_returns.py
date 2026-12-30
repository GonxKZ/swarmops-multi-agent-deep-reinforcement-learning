"""Every number here was worked out by hand. In those that have steps, one ends the episode and another one cuts it."""

import torch
from learning.scenes import plain

from swarmops.learning import returns

# Two seeds, five steps, one warehouse, one robot. Step 1 ends its episode. Step 3 is cut: what follows is the value of
# the last thing that was seen, 6, and not the 4 of the episode that begins after it.
REWARD = torch.tensor([[1.0, 2.0, 0.0, 4.0, 1.0], [0.0, 0.0, 0.0, 0.0, 8.0]])[..., None, None]
VALUE = torch.tensor([[2.0, 4.0, 8.0, 2.0, 4.0], [0.0, 0.0, 0.0, 0.0, 0.0]])[..., None, None]
FOLLOWING = torch.tensor([[4.0, 1000.0, 2.0, 6.0, 8.0], [0.0, 1000.0, 0.0, 0.0, 0.0]])[..., None, None]
ENDED = torch.tensor([False, True, False, False, False]).expand(2, 5)[..., None, None]
CUT = torch.tensor([False, False, False, True, False]).expand(2, 5)[..., None, None]


def test_the_advantage_forgets_an_end_and_values_a_cut() -> None:
    advantage = returns.advantage(REWARD, VALUE, FOLLOWING, ENDED, CUT, discount=0.5, gae_lambda=0.5)
    # Seed 0, from the end: 1 + 8/2 - 4 = 1; 4 + 6/2 - 2 = 5, alone; -7 + 5/4; 2 - 4 = -2, alone; 1 - 2/4
    assert plain(advantage[0].flatten()) == [0.5, -2.0, -5.75, 5.0, 1.0]
    # Seed 1 is paid after the cut, and what came before does not hear of it.
    assert plain(advantage[1].flatten()) == [0.0, 0.0, 0.0, 0.0, 8.0]


def test_the_target_values_the_action_that_the_other_network_prefers() -> None:
    never = float("-inf")
    online = torch.tensor([[1.0, 3.0, never, 2.0, 0.0], [5.0, never, never, never, never]])
    target = torch.tensor([[10.0, 4.0, never, 7.0, 8.0], [6.0, never, never, never, never]])
    following = returns.preferred(online, target)
    assert plain(following) == [4.0, 6.0]  # neither the 10 that the target prefers nor the 3 that chose
    reward, ended = torch.tensor([1.0, 1.0]), torch.tensor([False, True])
    assert plain(returns.one_step(reward, following, ended, discount=0.5)) == [3.0, 1.0]


def test_moving_further_than_the_clip_earns_nothing() -> None:
    ratio = torch.tensor([1.5, 0.5, 1.5, 0.5])
    advantage = torch.tensor([1.0, 1.0, -1.0, -1.0])
    expected = torch.tensor([1.2, 0.5, -1.5, -0.8])  # but a step in the wrong direction is paid for in full
    torch.testing.assert_close(returns.surrogate(ratio, advantage, clip=0.2), expected)


def test_each_seed_is_standardised_on_its_own() -> None:
    values = torch.tensor([[[1.0, 3.0]], [[100.0, 700.0]], [[5.0, 5.0]]])
    expected = torch.tensor([[[-1.0, 1.0]], [[-1.0, 1.0]], [[0.0, 0.0]]])
    torch.testing.assert_close(returns.standardise(values), expected)


def test_the_scale_of_the_returns_counts_all_that_was_seen() -> None:
    scale = returns.Scale(seeds=2, device=torch.device("cpu"))
    scale.update(torch.tensor([[1.0, 3.0], [10.0, 10.0]]))
    scale.update(torch.tensor([[5.0, 7.0], [10.0, 10.0]]))
    # Seed 0 has seen 1, 3, 5 and 7: mean 4 and variance 5. Seed 1 always sees the same, and 0.1 is the least deviation.
    normalised = scale.normalise(torch.tensor([[4.0, 4.0 + 5**0.5], [10.0, 10.1]]))
    torch.testing.assert_close(normalised, torch.tensor([[0.0, 1.0], [0.0, 1.0]]), atol=1e-5, rtol=0)
    torch.testing.assert_close(scale.restore(torch.tensor([[1.0], [2.0]])), torch.tensor([[4.0 + 5**0.5], [10.2]]))


def test_before_seeing_any_return_the_scale_changes_nothing() -> None:
    scale = returns.Scale(seeds=1, device=torch.device("cpu"))
    assert plain(scale.restore(torch.tensor([[-3.0, 0.5]]))) == [[-3.0, 0.5]]


def test_a_scale_goes_on_from_its_state() -> None:
    some, other = (returns.Scale(seeds=1, device=torch.device("cpu")) for _ in range(2))
    some.update(torch.tensor([[1.0, 3.0]]))
    other.load_state_dict(some.state_dict())
    for scale in (some, other):
        scale.update(torch.tensor([[5.0, 7.0]]))
    assert plain(other.restore(torch.tensor([[1.0]]))) == plain(some.restore(torch.tensor([[1.0]])))
