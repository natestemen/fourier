"""Check the full scattering identity modulo a right convolution."""
from itertools import permutations

import numpy as np
import pytest

from experiments import frame_tree as tree
from experiments.frame_geometric import grid, predicted


@pytest.mark.parametrize("n,g", [(2,.27), (3,.36), (4,.23)])
def test_comb_and_balanced_carrier(n, g):
    goal = predicted(n, g)
    comb = tree.tree(n, g, False)
    balanced = tree.tree(n, g, True)
    assert np.linalg.norm(goal-comb, 2) < 2.e-8
    relative = balanced @ goal.conj().T
    assert np.linalg.norm(relative.conj().T @ relative-np.eye(len(goal)), 2) < 2.e-8
    if n > 2:
        assert np.linalg.norm(goal-balanced, 2) > .05
    for left, _ in grid(n)[1].values():
        assert np.linalg.norm(relative @ left-left @ relative, 2) < 2.e-8


@pytest.mark.parametrize("n", [2,3,4,5])
def test_resonance_integrality_and_commutation(n):
    words = np.array(list(permutations(range(n))))
    swaps = grid(n)[1]
    completed = np.zeros((len(words),len(words)))
    for node in tree.merges(0,n,True):
        previous = np.zeros_like(completed)
        for p, x in tree.levels(words,swaps,*node):
            np.testing.assert_array_equal(x, x.T)
            np.testing.assert_array_equal(x*(p[:,None] == p[None,:]), previous)
            np.testing.assert_array_equal(x @ completed, completed @ x)
            np.testing.assert_array_equal(p*completed, p[:,None]*completed)
            vals = np.linalg.eigvalsh(x)
            np.testing.assert_allclose(vals, np.rint(vals), atol=1e-12)
            previous = x
        completed += previous
    np.testing.assert_array_equal(completed, sum(r for _,r in swaps.values()))
