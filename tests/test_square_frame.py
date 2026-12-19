"""Certificates and sparse factor checks for the shifted square corners."""

from fractions import Fraction
from math import comb

import numpy as np
import pytest

from experiments.spin_phase import corner_pairs, frame_gram
from experiments.square_frame import (
    _pieces, even_node, gram, odd_node, residues, scaling, sparse_frame, weight,
)


@pytest.mark.parametrize("p", [1, 2, 3, 4, 8, 15, 32])
def test_interlacing_residues_and_weighted_diagonal_dominance(p):
    u = residues(p)
    assert all(x > 0 for x in u)
    assert sum(u) == 1
    h = scaling(p)
    for i in range(p):
        x = 2*i
        assert h[i] == Fraction((4*i+1)*comb(2*i, i)**2, 16**i)
        assert 1 <= h[i] < 2
        assert u[i+1]/u[i] == (
            (1+Fraction(1, 4*(i+1)**2*(4*i+1)))
            * Fraction(4*(p-i)*(p+i+1), (2*p-2*i-1)*(2*p+2*i+3)))
        for j in range(p+1):
            z = (Fraction((x+1)**2, odd_node(i)-even_node(j))
                 - (Fraction(x*x, odd_node(i-1)-even_node(j)) if i else 0))
            assert z/(2*x+1) == (1 if i == j else -weight(i, j))
        assert sum(u[j]/(odd_node(i)-even_node(j)) for j in range(p+1)) == 0
        assert sum(weight(i, j)*u[j] for j in range(p+1) if i != j) == u[i]
        slack = h[i]-sum(weight(i, j)*h[j] for j in range(p) if i != j)
        assert slack >= h[i]/(4*(p-i)-2)
    if p >= 8:
        # The unscaled Laplacian proposal fails at the second corner.
        assert sum(weight(1, j) for j in range(p) if j != 1) > 1


@pytest.mark.parametrize("p", [3, 8, 13, 32])
def test_positive_separated_terms_cover_all_nonadjacent_pairs(p):
    seen = set()
    for i, j, w in corner_pairs(p):
        c = odd_node(i-1)
        assert 2*(odd_node(i+w-1)-c) <= even_node(j)-c
        d = 6
        terms = tuple(_pieces(p, i, j, w, d))
        assert len(terms) == 2*(d+1)
        approx = {}
        for left, right in terms:
            for a, x in left:
                for b, y in right:
                    assert min(x, y) >= 0
                    approx[a, b] = approx.get((a, b), 0)+x*y
        for (a, b), value in approx.items():
            assert (a, b) not in seen
            seen.add((a, b))
            assert -2e-14 <= 1-value/float(weight(a, b)) <= (d+3)*2**-d
    assert seen == {(a, b) for a in range(p) for b in range(a+2, p)}


@pytest.mark.parametrize("p", [1, 2, 6, 8, 17, 32])
@pytest.mark.parametrize("degree", [0, 4, 12])
def test_sparse_frame_and_spectator_conversion(p, degree):
    rows, size = sparse_frame(p, degree)
    levels = p.bit_length()
    assert size <= 2*p + 8*(degree+1)*levels*p
    assert max(map(len, rows)) <= 3 + 8*(degree+1)*levels*(levels+1)
    actual = frame_gram(rows)
    target = gram(p)
    lower = 1/(4*p-2)
    error = (degree+3)*2.**-degree
    for matrix in (actual, target):
        np.testing.assert_allclose(np.diag(matrix), 1., atol=2e-13, rtol=0)
        assert np.min(np.linalg.eigvalsh(matrix)) >= lower-2e-13
    assert np.min(actual-target) >= -2e-13
    assert np.linalg.norm(actual-target, 2) <= error+2e-13
    # An arbitrary square Cholesky gauge. The widened rows and the exact
    # comparison rows must lie in the very same physical p-dimensional span.
    factor = np.linalg.cholesky(target)
    sparse = np.zeros((p, size))
    for i, row in enumerate(rows):
        for j, val in row.items():
            sparse[i, j] = val

    def root(g, power):
        d, q = np.linalg.eigh(g)
        return (q*(d**power)) @ q.T

    rotate = np.linalg.solve(factor, root(target, .5)) @ root(actual, -.5) @ sparse
    np.testing.assert_allclose(rotate @ rotate.T, np.eye(p), atol=1e-12, rtol=0)
    np.testing.assert_allclose((sparse @ rotate.T) @ rotate, sparse, atol=1e-12, rtol=0)
    compared = factor @ rotate
    np.testing.assert_allclose(compared @ compared.T, target, atol=1e-12, rtol=0)
    assert np.max(np.linalg.norm(compared-sparse, axis=1)) <= error/(2*lower**.5)+2e-12
