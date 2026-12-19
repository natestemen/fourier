"""Independent finite checks of the alternating phase rigidity criterion."""

from itertools import combinations, permutations

import numpy as np
import pytest

from experiments.binary_clock import sign_space_dimension, split_sizes, twisted_phase


@pytest.mark.parametrize("t", [1, 3, 5, 7, 37])
def test_overlap_construction_and_termination(t):
    for p in range(2*t+1):
        sizes = split_sizes(t, p)
        caps = (p, 2*t-p, 2*t-p, 1+p)
        assert all(0 <= x <= c for x, c in zip(sizes, caps, strict=True))
        assert sum(sizes) == 2*t
        assert sizes[0]+sizes[1] == sizes[0]+sizes[2] == t
        second = p-sizes[0]+sizes[1]
        assert second == t+p%2
        if second != t:
            assert second%2 == 0


@pytest.mark.parametrize("t", [1, 3])
def test_all_binary_solutions_have_expected_dimension(t):
    assert sign_space_dimension(t) == 4*t


def test_non_diagonal_shape_twist_and_both_product_laws():
    e = frozenset({1, 3})
    c = frozenset({0, 3})
    d = twisted_phase(e, e)
    psi = np.ones(120)/np.sqrt(120)
    assert np.linalg.norm(d @ psi-psi) > 1
    assert np.linalg.norm(d-np.diag(np.diag(d))) > 1
    np.testing.assert_allclose(d, d.conj().T, atol=1e-13)
    np.testing.assert_allclose(d @ d, np.eye(120), atol=1e-13)
    labels = list(permutations(range(5)))
    for i, j in combinations(range(5), 2):
        s = list(range(5))
        s[i], s[j] = j, i
        left = [labels.index(tuple(s[x] for x in g)) for g in labels]
        right = [labels.index(tuple(g[x] for x in s)) for g in labels]
        if (i in e) == (j in e):
            for perm in (left, right):
                np.testing.assert_allclose(d[np.ix_(perm, perm)], d, atol=1e-13)
        if (i, j) == (0, 1):
            np.testing.assert_allclose(d @ d[np.ix_(left, left)], twisted_phase(e ^ c, e),
                                       atol=1e-13)
            np.testing.assert_allclose(d @ d[np.ix_(right, right)], twisted_phase(e, e ^ c),
                                       atol=1e-13)
