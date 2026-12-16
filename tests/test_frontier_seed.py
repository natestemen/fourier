"""All-column frontier tests with explicit moving labels on either axis."""
from itertools import combinations_with_replacement, permutations
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from frontier_seed import frontier_actions, frontier_transform, reseed  # noqa: E402
from seed_both import reference  # noqa: E402
from streaming_induction import fourier_basis, shape_of_word  # noqa: E402


@pytest.mark.parametrize("k", range(6))
def test_partial_cut_matches_direct_fourier_on_every_ordered_fiber(k):
    n = 5
    cut = frontier_transform((n,)*k + (0,)*(n-k))
    rows = {key: j for j, key in enumerate(cut.basis)}
    small = reference(k)
    group = tuple(permutations(range(1, k+1)))
    expected = np.zeros_like(cut.matrix)
    for col, p in enumerate(permutations(range(1, n+1))):
        outside = tuple(enumerate(p[k:], k+1))
        free = sorted(p[:k])
        reduced = tuple(free.index(i)+1 for i in p[:k])
        for (shape, left, right), coeff in zip(fourier_basis(k), small[:, group.index(reduced)]):
            path = (tuple(shape_of_word(right[:i]) for i in range(k))
                    + (shape,) + tuple(shape_of_word(left[:i]) for i in reversed(range(k))))
            expected[rows[outside, path], col] = coeff.real
    np.testing.assert_allclose(cut.matrix, expected, atol=2e-14, rtol=0)


@pytest.mark.parametrize("heights,start,size,right", [
    ((4, 4, 0, 0), 0, 4, False),
    ((5, 5, 5, 0, 0), 1, 4, False),
    ((5, 5, 5, 5, 0), 0, 3, False),
    ((5, 4, 4, 4, 1), 1, 3, False),
    ((5, 4, 4, 4, 1), 1, 3, True),
    ((4, 4, 4, 1, 0), 1, 3, False),
    ((4, 4, 4, 1, 0), 0, 3, True),
])
def test_midstream_action_and_change_of_seed(heights, start, size, right):
    cut = frontier_transform(heights)
    source, target = frontier_actions(cut, start, size, right)
    f = cut.matrix
    np.testing.assert_allclose(target, f @ source @ f.T, atol=2e-14, rtol=0)
    actual, discrepancy = reseed(cut, source, target, size)
    assert discrepancy < 2e-14
    np.testing.assert_allclose(actual, f, atol=2e-14, rtol=0)
    # Require a nontrivial Young action in the very same column that
    # moves exterior labels. A two-letter straight prefix only gives a
    # sign, while a skew pair beyond a prefix can also mix two paths.
    moves = np.array([[a != b for a, _ in cut.basis] for b, _ in cut.basis])
    assert np.min(target[:, moves]) < -0.01
    if start:
        assert np.max(np.count_nonzero(target*moves, axis=1)) > 1


@pytest.mark.parametrize("n", range(1, 5))
def test_every_staircase_and_every_legal_adjacent_generator(n):
    for ascending in combinations_with_replacement(range(n+1), n):
        h = ascending[::-1]
        cut = frontier_transform(h)
        f = cut.matrix
        np.testing.assert_allclose(f.T @ f, np.eye(len(f)), atol=2e-14, rtol=0)
        for right in (False, True):
            reach = h if right else tuple(sum(x >= i for x in h) for i in range(1, n+1))
            for start in range(n-1):
                if reach[start] == reach[start+1]:
                    source, target = frontier_actions(cut, start, 2, right)
                    np.testing.assert_allclose(target[1] @ f, f @ source[1], atol=2e-14, rtol=0)


def test_crossing_a_staircase_corner_is_not_a_band_action():
    cut = frontier_transform((4, 3, 3, 1))
    with pytest.raises(ValueError, match="constant reach"):
        frontier_actions(cut, 0, 3, right=True)
    with pytest.raises(ValueError, match="constant reach"):
        frontier_actions(cut, 0, 3, right=False)
    with pytest.raises(ValueError, match="heights"):
        frontier_transform((1, 3, 2))
