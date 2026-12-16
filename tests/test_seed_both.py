"""Exhaustive dense checks of both-side matrix units and the signed grid."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from seed_both import _side, biased_seed, both_sides, reference  # noqa: E402
from streaming_induction import partitions, shape_of_word, tableau_contents  # noqa: E402


@pytest.mark.parametrize("right", [False, True])
def test_biased_seed_has_prescribed_character(right):
    for n in range(1, 14):
        for part in partitions(n):
            shape = tuple(part)
            for cutoff in (1, 2, 4):
                runs, word = biased_seed(shape, cutoff, right)
                assert shape_of_word(word) == shape
                c = tableau_contents(word)
                j = 0
                for width, sign in runs:
                    assert all(c[i]-c[i-1] == sign for i in range(j+1, j+width))
                    j += width
                assert j == n
                long_sign = -1 if right else 1
                assert sum(s == long_sign for _, s in runs) <= n//(cutoff+1)
                assert sum(s != long_sign for _, s in runs) <= cutoff


@pytest.mark.parametrize("right", [False, True])
def test_independent_actions_and_orthogonal_saved_labels(right):
    f = reference(5)
    entries = _side(5, (2, 3), right, 1)
    eye = np.eye(len(f))
    np.testing.assert_allclose(sum(a.T @ a for _, a, _ in entries), eye, atol=2e-14)
    np.testing.assert_allclose(sum(b @ b.T for _, _, b in entries), eye, atol=2e-14)
    for _, a, b in entries:
        np.testing.assert_allclose(f @ a, b.T @ f, atol=2e-14, rtol=0)
    # A transpose error may preserve unitarity but must fail this intertwiner.
    assert max(np.linalg.norm(f @ a - b @ f) for _, a, b in entries) > 1


@pytest.mark.parametrize("left,right,cutoff", [
    ((3,), (3,), 1),
    ((4,), (4,), 2),
    ((3, 1), (1, 3), 1),
    ((4, 1), (1, 4), 1),
    ((3, 2), (2, 3), 2),
    ((5,), (5,), 2),
])
def test_complete_two_sided_transform(left, right, cutoff):
    n = sum(left)
    matrix, leak = both_sides(n, left, right, cutoff)
    assert leak < 2e-14
    np.testing.assert_allclose(matrix, reference(n), atol=2e-14, rtol=0)
    np.testing.assert_allclose(matrix.T @ matrix, np.eye(len(matrix)), atol=2e-14, rtol=0)


def test_illegal_schedule():
    with pytest.raises(ValueError, match="composition"):
        both_sides(4, (2, 1), (4,))
    with pytest.raises(ValueError, match="cutoff"):
        biased_seed((2, 1), -1)
