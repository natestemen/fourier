"""Exact small checks for many paths, nonconstant weights and the trivial sector."""
from itertools import permutations
from math import factorial, prod, sqrt

import numpy as np
import pytest

from experiments.mark_current import angular, current, inverse, orbits, physical
from experiments.streaming_induction import partitions
from experiments.strip_lift import representation, tableaux


@pytest.mark.parametrize("m,k", [(0, 3), (1, 3), (2, 3), (3, 2), (4, 2)])
def test_lax_operators_and_angular_compression(m, k):
    groups = orbits(m, k)
    pos = {st:i for i, st in enumerate(groups)}
    inv = [pos[inverse(st)] for st in groups]

    def flip(mat):
        return mat[inv][:, inv]

    u, v = np.random.default_rng(42).normal(size=(2, k))
    weighted = np.zeros((len(pos), len(pos)))
    terms = []
    for i in range(k):
        x = current(groups, i)
        np.testing.assert_allclose(x, physical(groups, m, i), atol=2e-13)
        np.testing.assert_allclose(flip(x), physical(groups, m, i, left=True), atol=2e-13)
        weighted += u[i]*x+v[i]*flip(x)
        terms.extend([x, flip(x)])
    for i, x in enumerate(terms):
        for y in terms[:i]:
            np.testing.assert_allclose(x @ y, y @ x, atol=2e-13)
    correction = sum(current(groups, i, u)+flip(current(groups, i, v)) for i in range(k))
    d = max(2, 2*m+1)
    np.testing.assert_allclose(angular(groups, u, v, d)+correction, weighted, atol=2e-13)
    np.testing.assert_allclose(angular(groups, np.ones(k), np.zeros(k), d),
                               sum(terms[::2]), atol=2e-13)


@pytest.mark.parametrize("m,k", [(4, 1), (8, 2), (5, 3), (4, 4)])
def test_row_prefix_acts_on_both_standard_indices(m, k):
    for part in partitions(k):
        shape = tuple(part)
        outer = (m,)+shape
        d, big = len(tableaux(shape)), len(tableaux(outer))
        ids = [tableaux(outer).index((1,)*m+tuple(r+1 for r in p)) for p in tableaux(shape)]
        scalar = sqrt(factorial(m)*factorial(k)*big/(factorial(m+k)*d))
        p = prod((m-j)/(m-j+sum(r > j for r in shape)) for j in range(shape[0]))
        assert np.isclose(scalar**2, p)
        if m == 4*k:
            assert p > .5
        for g in permutations(range(1, k+1)):
            perm = tuple(range(1, m+1))+tuple(m+i for i in g)
            block = representation(outer, perm)[np.ix_(ids, ids)]
            np.testing.assert_allclose(block, representation(shape, g), atol=2e-13)


def test_doubled_sine_tags_recover_orientation_and_equality():
    from experiments.mark_current import tagged_coefficient

    for m, k in [(1, 4), (4, 5), (11, 3)]:
        u = np.random.default_rng(13).normal(size=k)
        for i in range(k):
            for j in range(i+1, k):
                for d in range(-m, m+1):
                    got = tagged_coefficient(m, i, j, d, u)
                    np.testing.assert_allclose(got, u[i if d < 0 else j], atol=2e-13)
