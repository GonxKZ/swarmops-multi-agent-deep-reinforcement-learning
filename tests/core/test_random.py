"""NumPy ships the same generator, written by other people: it is the arbiter of ours."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from swarmops import _core
from swarmops.contracts.grid import Use

WORD = st.integers(0, 2**64 - 1)
DOMAIN = 0x537761726D4F7073  # "SwarmOps" in ASCII


@given(counter=st.integers(0, 2**256 - 1), key=st.tuples(WORD, WORD))
def test_philox_gives_the_same_bits_as_numpy(counter: int, key: tuple[int, int]) -> None:
    before = (counter - 1) % 2**256  # NumPy adds one to the counter before each block
    words = [before >> shift & 2**64 - 1 for shift in (0, 64, 128, 192)]
    expected = np.random.Philox(counter=np.array(words, np.uint64), key=np.array(key, np.uint64)).random_raw(4)
    a, b, c, d = (counter >> shift & 2**64 - 1 for shift in (0, 64, 128, 192))
    assert _core.philox4x64((a, b, c, d), key) == tuple(int(word) for word in expected)


@given(seed=WORD, moment=st.tuples(WORD, WORD, WORD), use=st.sampled_from(Use))
def test_a_draw_is_one_word_of_the_block_of_its_moment(seed: int, moment: tuple[int, int, int], use: Use) -> None:
    env, episode, step = moment
    envs, episodes, steps = (np.array([value, 0], np.uint64) for value in moment)
    draws = _core.draw(seed, envs, episodes, steps, use, 9)
    assert draws.shape == (2, 9)
    for index in range(9):
        block = _core.philox4x64((step, episode, env, use << 32 | index // 4), (seed, DOMAIN))
        assert draws[0, index] == block[index % 4]


@given(seed=WORD, env=WORD, episode=st.integers(0, 2**32), robots=st.integers(12, 255))
def test_robots_of_a_warehouse_show_different_numbers(seed: int, env: int, episode: int, robots: int) -> None:
    envs, episodes = np.array([env, env], np.uint64), np.array([episode, episode + 1], np.uint64)
    now, later = _core.marks(seed, envs, episodes, robots)
    assert len(set(now.tolist())) == robots
    assert now.min() >= 1
    assert now.tolist() != later.tolist()  # twelve draws out of 255 coincide once in 10**28


@given(seed=WORD, env=WORD, episode=WORD, robots=st.integers(1, 255))
def test_marks_come_from_shuffling_all_the_numbers(seed: int, env: int, episode: int, robots: int) -> None:
    where = np.array([env], np.uint64), np.array([episode], np.uint64)
    draws = _core.draw(seed, *where, np.zeros(1, np.uint64), Use.MARK, robots)[0].tolist()
    numbers = list(range(1, 256))
    for robot, draw in enumerate(draws):
        other = robot + (draw * (255 - robot) >> 64)
        numbers[robot], numbers[other] = numbers[other], numbers[robot]
    assert _core.marks(seed, *where, robots)[0].tolist() == numbers[:robots]


def test_arrays_that_do_not_fit_are_rejected() -> None:
    two, three = np.zeros(2, np.uint64), np.zeros(3, np.uint64)
    with pytest.raises(ValueError, match="same length"):
        _core.draw(0, two, two, three, Use.TIE, 1)
    with pytest.raises(ValueError, match="same length"):
        _core.marks(0, two, three, 4)
    with pytest.raises(ValueError, match="use"):
        _core.draw(0, two, two, two, 10, 1)
    with pytest.raises(ValueError, match="count"):
        _core.draw(0, two, two, two, Use.TIE, -1)
    with pytest.raises(ValueError, match="255 robots"):
        _core.marks(0, two, two, 256)
    with pytest.raises(TypeError):  # a float would lose bits on the way
        _core.draw(0, two.astype(np.float64), two, two, Use.TIE, 1)  # pyright: ignore[reportArgumentType]
