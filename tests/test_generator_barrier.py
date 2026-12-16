"""Representation checks of the three restricted readout bounds."""
from itertools import product
from pathlib import Path
from random import Random
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from generator_barrier import (  # noqa: E402
    commutator, elementary_diamonds, generators, hard_cube, is_standard,
    ramp, separation, star_blocks, tail_class, transpositions, two_squares,
    weighted_swaps,
)


@pytest.mark.parametrize("s,h", [(1, 8), (2, 16)])
def test_distant_square_witness(s, h):
    base, end = two_squares(s, h)
    assert sum(end) == 17*s*s
    stars, predicted = star_blocks(base, end, h)
    np.testing.assert_allclose(np.diagonal(stars, axis1=1, axis2=2), predicted,
                               atol=1e-12)
    z = tail_class(base, end)
    np.testing.assert_allclose(stars.sum(axis=0), z/h, atol=1e-12)
    assert np.linalg.eigvalsh(z)[-1] == pytest.approx(s**3, abs=1e-12)
    assert max(abs(np.diag(z/h))) <= 2*s*s/49
    width = (s*s + 127)//128
    witness = np.tensordot(ramp(len(stars), width), stars, axes=1)
    off = witness - np.diag(np.diag(witness))
    assert np.linalg.eigvalsh(off)[-1] >= s*s/16


@pytest.mark.parametrize("shape", [(3, 1, 1), (3, 2, 1), (3, 3, 2)])
def test_covariance_and_interval_normalization(shape):
    n = sum(shape)
    h = max(shape[0]-1, len(shape)-1)
    stars, _ = star_blocks((), shape, h)
    ops = transpositions(shape)
    a = ramp(n, n-1)
    witness = np.tensordot(a, stars, axes=1)
    for (i, j), op in ops.items():
        np.testing.assert_allclose(commutator(witness, op),
                                   (a[i]-a[j])*commutator(stars[i], op), atol=1e-12)
    for i in range(1, n):
        for start in range(i):
            interval = sum(ops[j, i] for j in range(start, i))
            weighted = sum((a[i]-a[j])*ops[j, i] for j in range(start, i))
            np.testing.assert_allclose(commutator(witness, interval),
                                       commutator(stars[i], weighted), atol=1e-12)
            assert np.linalg.norm(weighted, ord=2) <= h*(a[i]-a[start])+1e-12


@pytest.mark.parametrize("width", [2, 4])
def test_all_small_independent_diamonds(width):
    labels, pairs = elementary_diamonds(width)
    for choices in product([False, True], repeat=len(pairs)):
        changed = labels.copy()
        for (a, b), toggle in zip(pairs, choices):
            assert abs((a[1]-a[0]) - (b[1]-b[0])) == 2
            assert min(labels[a], labels[b]) >= width*width
            if toggle:
                changed[a], changed[b] = changed[b], changed[a]
        assert is_standard(changed)


@pytest.mark.parametrize("k", [1, 2])
def test_residue_order_freely_swappable(k):
    labels, pairs = hard_cube(k)
    rng = Random(6223)
    assert len(pairs) >= len(labels)//8
    assert len({x for p in pairs for x in p}) == 2*len(pairs)
    for a, b in pairs:
        if rng.getrandbits(1):
            labels[a], labels[b] = labels[b], labels[a]
    assert is_standard(labels)
    assert min(separation(labels, pair, k) for pair in pairs) >= 2*k*k


def test_weighted_exchange_on_full_small_skew_sector():
    # Four cells in one layer.  A swap can create or destroy the cutoff.
    base = (5, 4, 3, 2, 1)
    end = (6, 5, 3, 2, 2, 1)
    pairs = (((0, 5), (1, 4)), ((4, 1), (5, 0)))
    w = weighted_swaps(base, end, pairs, 1)
    assert w.shape == (24, 24)
    assert np.count_nonzero(w) == 24
    np.testing.assert_array_equal(w, w.T)
    assert not np.any(np.diag(w))
    for op in generators(base, end):
        c = commutator(w, op)
        assert np.linalg.norm(c, ord=1) <= 4
        np.testing.assert_allclose(c, -c.T, atol=1e-12)
