"""Reference checks for the window version of the one-mark transform."""
from math import comb

import numpy as np
import pytest

from experiments.mark_erase import (
    chain, contrasts, labels, laplacian, lift, occupied, subdet, subsets,
    trim_pair, weighted,
)
from experiments.word_mark import corners, sweep


@pytest.mark.parametrize("n", range(1, 10))
def test_exterior_columns_equal_signed_sweeps(n):
    for lam, row in corners(n):
        x = lam[row]-row-1+n
        s = occupied(lam, n)
        u = contrasts(2*n, x)
        col = sweep(lam, row)
        assert abs(sum(a*a for a in col.values()) - 1.) < 2e-12
        for nu, value in col.items():
            assert abs(subdet(u, occupied(nu, n), s) - value) < 2e-12


@pytest.mark.parametrize("m", range(2, 7))
def test_shifted_laplacian_all_cutoffs(m):
    basis = subsets(m)
    gates = {x: lift(contrasts(m, x)) for x in range(1, m)}
    for cutoff in range(-1, comb(m, 2)+2):
        matrix = laplacian(m, cutoff)
        vals = np.linalg.eigvalsh(matrix)
        columns = list(labels(m, cutoff))
        assert sum((vals > 1.e-8) & (vals < m-1.e-8)) == len(columns)
        for s, x in columns:
            v = gates[x][:, basis.index(s)]
            assert np.linalg.norm(matrix @ v-x*v) < 2e-12


@pytest.mark.parametrize("length", [0.3, 1., 2.75, 7., 51.])
def test_weighted_sentinel(length):
    for d in range(1, 19):
        assert np.linalg.norm(weighted(d, length) - chain(d, length)) < 2e-12


@pytest.mark.parametrize("right", [False, True])
@pytest.mark.parametrize("cutoff", [4, 6, 8, 10])
def test_spectral_extension_and_adjoint(right, cutoff):
    old, new, block = trim_pair(4, 2, cutoff, right)
    assert old.shape[1] >= 2
    assert np.linalg.norm(block @ old - new) < 2e-12
    assert np.linalg.norm(block.T @ new - old) < 2e-12
    assert np.linalg.norm(block.T @ block - old @ old.T) < 2e-12
