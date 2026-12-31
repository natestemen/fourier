"""Numerical tests of the two-axis scattering identity and its child actions."""

import numpy as np
import pytest

from experiments.frame_geometric import grid, predicted
from experiments.frame_tree import tree as one_tree
from experiments.merge_fusion import cell, tree, child_action


@pytest.mark.parametrize("n,g", [(2, .43), (3, .36), (4, .23)])
def test_double_tree_factorization(n, g):
    cc = predicted(n, g)
    tc = one_tree(n, g)
    ct = tree(n, g, False, True)
    tt = tree(n, g)
    np.testing.assert_allclose(tree(n, g, True, False), tc, atol=2e-8)
    np.testing.assert_allclose(tree(n, g, row_first=False), tt, atol=2e-8)
    np.testing.assert_allclose(tt, tc @ cc.conj().T @ ct, atol=2e-8)
    np.testing.assert_allclose(tt.conj().T @ tt, np.eye(len(tt)), atol=2e-8)
    if n > 2:
        assert np.linalg.norm(tt-tc) > .05
    for l, r in grid(n)[1].values():
        u = tc @ cc.conj().T
        v = ct @ cc.conj().T
        np.testing.assert_allclose(u @ l, l @ u, atol=2e-8)
        np.testing.assert_allclose(v @ r, r @ v, atol=2e-8)


@pytest.mark.parametrize("n", [3, 4])
def test_subword_restriction(n):
    g = .31
    u = tree(n, g)
    swaps = grid(n)[1]
    for a, b in [(0, n//2), (n//2, n)]:
        for j in range(a+1, b):
            result = u.conj().T @ swaps[j-1, j][0] @ u
            expected = child_action(n, g, a, b, (j-a-1, j-a))
            np.testing.assert_allclose(result, expected, atol=2e-8)


def test_crossed_children_commute_at_the_node():
    n = 4
    for a, c in [(2, 2), (1, 3), (2, 1)]:
        u = cell(n, a, c, .2)
        for (i, j), (l, r) in grid(n)[1].items():
            if not i < c <= j:
                np.testing.assert_allclose(u @ l, l @ u, atol=2e-8)
            if not i < a <= j:
                np.testing.assert_allclose(u @ r, r @ u, atol=2e-8)
