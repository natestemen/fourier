"""Checks of the two-sided color row on disjoint leaves."""
from math import sqrt

import numpy as np
import pytest

from experiments.ferrers_star import (
    differentiate, occupation_matrices, ordered_row, radius, spin_columns,
)
from experiments.sign_grid import words


@pytest.mark.parametrize('count', [1, 3, 9, 31])
def test_ordered_sweep(count):
    rng = np.random.default_rng(count)
    widths = [1 + j % 3 for j in range(count)]
    x = rng.standard_normal((5, sum(widths))) + 1j*rng.standard_normal((5, sum(widths)))
    x /= np.linalg.norm(x, 2)
    blocks = np.split(x, np.cumsum(widths)[:-1], axis=1)
    r = radius(count)
    for z in [r, 1j*r, r*(1+1j)/sqrt(2)]:
        assert np.linalg.norm(ordered_row(blocks, z), 2) <= 4*r
    np.testing.assert_allclose(differentiate(blocks, 7), x, atol=1.e-12)


@pytest.mark.parametrize('hist', [(2, 1, 1), (3, 1, 1, 1), (4, 2, 1)])
def test_compressed_occupation(hist):
    # For these histograms with three particles, (1) excludes exactly
    # the symmetric type. Every leaf has its own symmetric direction.
    expected, uncapped, capped, eig = occupation_matrices(hist)
    np.testing.assert_allclose(eig, eig.round(), atol=1.e-12)
    np.testing.assert_allclose(expected, uncapped, atol=1.e-13)
    assert np.linalg.norm(capped, 2) <= 1 + 1.e-13
    delta = capped - expected
    if sum(hist[1:]) < 3:
        np.testing.assert_allclose(delta, 0., atol=1.e-12)
        return
    assert np.linalg.norm(delta) > .1
    # Forward error annihilates every center word orthogonal to uniform.
    np.testing.assert_allclose(delta - delta.mean(axis=1, keepdims=True), 0., atol=1.e-12)
    # The adjoint check removes that direction separately from each leaf.
    offset = 0
    for j in range(1, len(hist)):
        leaf = list(hist)
        leaf[j] -= 1
        width = len(words(leaf))
        diff = delta[offset:offset+width]
        np.testing.assert_allclose(diff - diff.mean(axis=0), 0., atol=1.e-12)
        offset += width
    assert offset == len(delta)


@pytest.mark.parametrize("length", range(1, 8))
def test_lowering_all_magnetic_weights(length):
    basis = spin_columns(length)
    u = np.column_stack(list(basis.values()))
    np.testing.assert_allclose(u.T @ u, np.eye(2**length), atol=1.e-13)
    lower = np.zeros_like(u)
    for x in range(2**length):
        for k in range(length):
            if not (x >> k) & 1:
                lower[x + (1 << k), x] = 1.
    for (path, z), v in basis.items():
        total = path[-1]
        target = sqrt((total+z)*(total-z+2))/2 * basis.get((path, z-2), 0.)
        np.testing.assert_allclose(lower @ v, target, atol=1.e-13)
