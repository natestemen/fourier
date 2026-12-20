"""Test traced suffix products, conditional LCU normalization, and mode recovery."""
from itertools import combinations, permutations, product
from math import ceil, prod, sqrt

import numpy as np
import pytest

from experiments.corner_blades import amplified_frames, return_factor, traced_volume
from experiments.spin_phase import blade, gamma
from experiments.square_frame import gram


@pytest.mark.parametrize("corners", [
    (0,), (3,), (0, 1), (3, 0), (0, 2, 1), (2, 4, 6), (1, 0, 2, 3),
    (4, 0, 6, 3), (0, 1, 2, 3, 4),
])
def test_principal_blade_coefficient(corners):
    matrix = gram(max(corners)+1)[np.ix_(corners, corners)]
    r = len(corners)
    volume = blade(gamma(r+r%2), (1 << r)-1)
    predicted = sqrt(np.linalg.det(matrix))*return_factor(corners)*volume
    np.testing.assert_allclose(traced_volume(corners), predicted, atol=3e-12, rtol=0)


def test_linear_combination_recovers_every_orthogonal_blade():
    corners = (0, 3, 6, 9)
    b = np.linalg.cholesky(gram(max(corners)+1)[np.ix_(corners, corners)])
    z, u = np.linalg.eigh(b @ b.T)
    change = (u/np.sqrt(z)) @ u.T
    orthogonal = change @ b
    spin = gamma(4)
    axes = np.einsum("ij,jab->iab", orthogonal, spin)
    for r in range(1, 5):
        for subset in combinations(range(4), r):
            recovered = np.zeros((4, 4), complex)
            for selection in permutations(range(4), r):
                coeff = prod(change[i, j] for i, j in zip(subset, selection, strict=True))
                selected = [corners[i] for i in selection]
                a = return_factor(selected)
                for basis in combinations(range(4), r):
                    mask = sum(1 << i for i in basis)
                    traced = a*np.linalg.det(b[np.ix_(selection, basis)])*blade(spin, mask)
                    recovered += coeff*traced/a
            expected = blade(axes, sum(1 << i for i in subset))
            np.testing.assert_allclose(recovered, expected, atol=2e-12, rtol=0)


@pytest.mark.parametrize("p", [4, 8, 16, 40, 64, 128])
def test_sparse_group_bounds(p):
    gap = ceil(4*p**(1/3))
    matrix = gram(p)
    for start in range(min(gap, p)):
        corners = tuple(range(start, p, gap))
        z, u = np.linalg.eigh(matrix[np.ix_(corners, corners)])
        change = (u/np.sqrt(z)) @ u.T
        assert np.prod(np.abs(change).sum(axis=1))/return_factor(corners) < 2


@pytest.mark.parametrize("p, gap", list(product([4, 8, 16, 32, 64], [2, 4, 8])))
def test_principal_angles_and_amplification(p, gap):
    low, rounds, y, result = amplified_frames(p, gap)
    assert low >= 1/(10*sqrt(p))
    assert rounds <= 10*sqrt(p)
    np.testing.assert_allclose(result, y, atol=3e-12, rtol=0)
