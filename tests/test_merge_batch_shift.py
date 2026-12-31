"""Ordered composition versus routed endpoint permutations and JM resolvents."""
import numpy as np
import pytest

from experiments.merge_batch_shift import destinations, block


@pytest.mark.parametrize("n", [2, 4, 8, 19])
def test_batched_star_transpositions(n):
    rng = np.random.default_rng(n)
    for r in [0, 1, 2, 5, 12, 39, 100, 223]:
        for choices in (rng.integers(n-1, size=r), [0]*r):
            order = list(range(n))
            for i in choices:
                order[i], order[-1] = order[-1], order[i]
            np.testing.assert_array_equal(destinations(n, choices), np.argsort(order))


@pytest.mark.parametrize("n,a,r", [(2, 2, 15), (3, 3, 9), (4, 6, 7), (5, 7, 6)])
def test_positive_average(n, a, r):
    eye = np.eye(n)
    jm = np.zeros_like(eye)
    for i in range(n-1):
        swap = eye.copy()
        swap[[i, -1]] = swap[[-1, i]]
        jm += swap
    ideal = (a-n+1)*np.linalg.inv(a*eye-jm)
    actual = block(n, a, r)
    np.testing.assert_allclose(actual, ideal @ (eye-np.linalg.matrix_power(jm/a, r)),
                               atol=1e-11)
    assert np.linalg.norm(ideal-actual, 2) == pytest.approx(((n-1)/a)**r)
