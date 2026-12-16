"""Averaging, spin clipping, legal sectors and nested differences."""

from itertools import product
from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
from average_upgrade import (  # noqa: E402
    cutoff_error, legal, nested_values, split_gram, terms,
)
from streaming_induction import fourier_basis, tableaux  # noqa: E402


@pytest.mark.parametrize("n", [2, 3, 4])
def test_shared_index_partial_trace_with_arbitrary_leakage(n):
    size = len(fourier_basis(n))
    rng = np.random.default_rng(312+n)
    error = rng.normal(size=(size+7, size)) + 1j*rng.normal(size=(size+7, size))
    gram, expected = split_gram(n, error)
    np.testing.assert_allclose(gram, expected, atol=2e-13)


def test_one_exposed_index_is_not_mixed():
    shape = (3, 1)
    labels = fourier_basis(sum(shape))
    fixed = tableaux(shape)[0]
    err = np.diag([-2.*(s == shape and p == fixed) for s, p, q in labels])
    gram, _ = split_gram(sum(shape), err)
    assert np.linalg.norm(gram, 2) == pytest.approx(4)
    assert np.linalg.norm(err)**2/len(tableaux(shape))**2 == pytest.approx(4/3)


@pytest.mark.parametrize("x", [(0, 2, 4, 6), (0, 1, 3, 4), (-2, 0, 1, 2)])
def test_selected_shifted_scalar_for_every_pivot_tuple(x):
    ops = terms(x, 1.08, 4)
    for seq in product(range(len(x)), repeat=4):
        nested = ops[seq[0]]
        for j in seq[1:]:
            nested = ops[j] @ nested - nested @ ops[j]
        np.testing.assert_allclose(nested_values(x, seq, 1.08, 4), nested, atol=1e-12)


@pytest.mark.parametrize("x", [(0, 1, 3, 4), (0, 2, 4, 6, 8), (1, 2, 3, 6, 8, 9)])
def test_clipped_legal_spin_and_normalized_frobenius_bound(x):
    ids = legal(x)
    other = [i for i in range(1 << len(x)) if i not in ids]
    h = terms(x, 1.2, 4).sum(axis=0)
    np.testing.assert_allclose(h, h.T)
    np.testing.assert_allclose(h[np.ix_(ids, other)], 0)
    counts = np.bincount([i.bit_count() for i in ids])
    assert counts[len(x)//2] == max(counts)
    gap, upper, op = cutoff_error(x, 1.2)
    assert 0 < gap <= upper+1e-13
    assert gap < op
    assert cutoff_error(x, len(x)+1)[0] < 1e-13


@pytest.mark.parametrize("x", [(0, 2, 4, 6), (0, 1, 3, 4), (0, 1, 2, 4)])
def test_three_free_run_trajectory_and_braid(x):
    """All strip lengths vary. Grouping by the other letter keeps every local state."""
    from scipy.linalg import expm

    words = [w for w in product(range(3), repeat=len(x))
             if all(x[j+1]-x[j] > 1 or w[j] <= w[j+1] for j in range(len(x)-1))]
    swaps = []
    for a in [0, 1]:
        groups = {}
        for col, w in enumerate(words):
            positions = tuple(j for j, v in enumerate(w) if a <= v <= a+1)
            mask = sum(1 << h for h, j in enumerate(positions) if w[j] == a)
            groups.setdefault(positions, []).append((mask, col))
        u = np.zeros((len(words), len(words)), complex)
        for positions, entries in groups.items():
            local = tuple(x[j] for j in positions)
            states, ids = zip(*sorted(entries))
            assert list(states) == legal(local)
            if not local:
                u[ids[0], ids[0]] = 1
                continue
            h = terms(local, len(x)+1, 4).sum(axis=0)
            mat = (1j)**(-len(local))*expm(.5j*np.pi*h)
            u[np.ix_(ids, ids)] = mat[np.ix_(states, states)]
        np.testing.assert_allclose(u @ u, np.eye(len(u)), atol=2e-13)
        swaps.append(u)
    a, b = swaps
    np.testing.assert_allclose(a @ b @ a, b @ a @ b, atol=2e-13)
