"""Compare physical and compact sweeps and detect a broken internal wire."""
from itertools import permutations

import numpy as np
import pytest

from experiments import merge_fusion as physical_tree
from experiments import merge_telescope as ref
from experiments import recoupling_tree as compact_tree
from experiments.frame_geometric import grid
from experiments.merge_crystal import inverse_rsk


@pytest.mark.parametrize("mode,n,balanced", [
    ("plain", 4, True), ("phase", 4, False), ("phase", 5, True),
])
def test_only_root_gauges_survive(monkeypatch, mode, n, balanced):
    monkeypatch.setattr(physical_tree, "cell", ref.physical)
    values = compact_tree.tree(n)
    positions = compact_tree.tree(n, comb=not balanced)
    expected = np.column_stack([ref.endpoint(w, values, positions, mode)
                                for w in permutations(range(n))])
    for row_first in (True, False):
        actual = physical_tree.tree(n, mode, positions=balanced, row_first=row_first)
        np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_arbitrary_dense_compact_cells(monkeypatch):
    n = 4
    values = compact_tree.tree(n, comb=True)
    positions = compact_tree.tree(n)

    def sweep():
        cols = [compact_tree.tree_column(w, values, positions, schedule="levels")
                for w in permutations(range(n))]
        keys = sorted(set().union(*cols), key=repr)
        return keys, np.array([[d.get(k, 0) for d in cols] for k in keys])

    keys, ordinary = sweep()
    monkeypatch.setattr(compact_tree, "_move", ref.dense_move)
    other, dense = sweep()
    assert other == keys
    monkeypatch.setattr(physical_tree, "cell", ref.physical)
    w = physical_tree.tree(n, "dense", values=False)
    np.testing.assert_allclose(ordinary @ w, dense, atol=1e-12)
    np.testing.assert_allclose(w.conj().T @ w, np.eye(len(w)), atol=1e-12)


@pytest.mark.parametrize("balanced", [False, True])
def test_changing_active_slots(monkeypatch, balanced):
    # In the balanced grid the active three slots induce both three-leaf trees.
    monkeypatch.setattr(physical_tree, "cell", ref.physical)
    n = 5
    w = physical_tree.tree(n, "phase", positions=balanced)
    for i, j in [(0, 1), (2, 3), (3, 4), (2, 4)]:
        a, b = (0, 2) if i == 0 else (2, 5)
        expected = physical_tree.child_action(n, "phase", a, b, (i-a, j-a))
        left = grid(n)[1][i, j][0]
        np.testing.assert_allclose(w.conj().T @ left @ w, expected, atol=1e-12)


def test_uncancelled_phase_couples_axes(monkeypatch):
    # Flip the position fork (1),(1) -> (2) at the first 2-by-2 square.
    pair = ((1, 1, 1, 2), (1, 1, 2, 1))
    def sign(w):
        return -1 if w[:2] == (0, 1) else 1

    minor = [[sign(inverse_rsk(p, q)) for q in pair] for p in pair]
    np.testing.assert_array_equal(minor, [[-1, 1], [1, 1]])
    monkeypatch.setattr(physical_tree, "cell", ref.physical)
    w = physical_tree.tree(4, "plain")
    # In a five-letter parent the first four values either fill slots 0..3
    # or fill slots 1..4. The latter never activate the faulty fork.
    phase = np.array([sign(v) for v in permutations(range(4))])
    left = grid(4)[1][1, 2][0]
    ideal = w.conj().T @ left @ w
    error = np.linalg.norm(phase[:, None] * ideal * phase - ideal, ord=2)
    np.testing.assert_allclose(error, np.sqrt(3), atol=1e-12)
