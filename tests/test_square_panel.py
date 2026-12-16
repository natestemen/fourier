"""Whole panels constructed by highest-weight projection and ordered QR."""

from fractions import Fraction
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import square_panel as sp  # noqa: E402
from panel_swap import _chain_basis, direct_panel  # noqa: E402


CASES = [
    ((1,), (3, 2), ((1, -1),)*2, ((1, 1),)*2),
    ((2, 1), (4, 3, 2), ((2, -1), (1, -1)), ((2, 1), (1, 1))),
    ((1,), (4, 3, 2), ((2, -1),)*2, ((2, 1),)*2),
    ((2,), (5, 3, 2), ((1, -1), (2, -1), (1, -1)), ((2, 1), (1, 1), (1, 1))),
    ((3, 1), (3, 2, 2, 1), ((1, -1),)*2, ((1, 1),)*2),
    ((3, 2, 1), (4, 3, 2, 1), ((2, 1),), ((2, -1),)),
    ((3, 3, 3, 1), (3, 3, 3, 3), ((1, -1),), ((1, 1),)),
    ((), (3, 2, 1), ((2, -1), (0, 1), (1, 1)), ((1, -1), (2, 1))),
]


def _indices(base, frame, basis, order):
    indices = []
    for chain in frame.chains:
        old = base
        occ = [None]*len(order)
        for pos, shape in zip(order, chain):
            new = shape + (0,)*(len(base)-len(shape))
            occ[pos] = tuple(a-b for a, b in zip(new, old))
            old = new
        indices.append(basis.index(tuple(occ)))
    return indices


@pytest.mark.parametrize("base,end,left,right", CASES)
def test_ordered_qr_and_row_pair_product_give_the_physical_panel(base, end, left, right):
    actual, source, target = sp.factor_panel(base, end, left, right)
    x, q = _chain_basis(base, end, left+right)
    y, p = _chain_basis(base, end, right+left)
    panel = direct_panel(base, end, sum(h for h, _ in left), sum(h for h, _ in right))
    expected = p[:, [y.index(s) for s in target.chains]].T @ panel @ q[:, [x.index(s) for s in source.chains]]
    np.testing.assert_allclose(actual, expected, atol=3e-13, rtol=0)
    np.testing.assert_allclose(actual.T @ actual, np.eye(len(actual)), atol=2e-13)
    basis, scale, gram = sp.row_gram(base, end, left+right)
    np.testing.assert_allclose(gram, gram.T, atol=2e-13)
    assert np.linalg.eigvalsh(gram).min() > -2e-13
    pbase = base + (0,)*(len(end)-len(base))
    a = tuple(range(len(left)))
    b = tuple(range(len(left), len(left)+len(right)))
    indices = []
    for frame, order in ((source, a+b), (target, b+a)):
        v = _indices(pbase, frame, basis, order)
        indices.append(v)
        r = frame.triangular
        np.testing.assert_allclose(r.diagonal()**2, np.array(frame.pivot_squares, float), atol=3e-13)
        np.testing.assert_allclose(r.T @ r, float(scale)*gram[np.ix_(v, v)], atol=2e-13)
    g = gram[np.ix_(indices[1], indices[0])]
    np.testing.assert_allclose(target.triangular.T @ expected @ source.triangular,
                               float(scale)*g, atol=3e-13)
    if len(expected) <= 15:
        for j, i in np.ndindex(expected.shape):
            det = sp.bordered_entry(gram, *indices, i, j)
            assert det == pytest.approx(expected[j, i], abs=2e-13)


@pytest.mark.parametrize("r", [1, 2])
def test_square_carrier_projection_probability(r):
    assert sp.seeded_success_dense(r) == pytest.approx(float(sp.seeded_success(r)), abs=2e-13)


def test_exponentially_small_square_overlap():
    assert sp.seeded_success(2) == Fraction(4, 21)
    assert sp.seeded_success(8) < Fraction(1, 10**11)
    for r in (1, 2, 4, 8, 16):
        assert sp.seeded_success(r) <= Fraction(3, 4)**(r*r)


def test_antichain_young_action_is_conjugated_regular_action():
    base, end = (3, 2, 1), (4, 3, 2, 1)
    factors = ((1, 1),)*4
    basis, scale, gram = sp.row_gram(base, end, factors)
    assert scale == 1
    rows = [tuple(occ.index(1) for occ in spec) for spec in basis]
    order = sorted(range(len(rows)), key=rows.__getitem__)
    labels = [rows[i] for i in order]
    g = gram[np.ix_(order, order)]
    eye = np.eye(len(labels))
    expected = eye.copy()
    smallest = Fraction(1)
    for i, j in combinations(range(4), 2):
        delta = 2*(j-i)
        lookup = tuple(j if k == i else i if k == j else k for k in range(4))
        swap = eye[[labels.index(tuple(lookup[c] for c in word)) for word in labels]]
        expected = expected @ ((delta*eye-swap)/(delta+1))
        smallest *= Fraction(delta-1, delta+1)
    np.testing.assert_allclose(g, expected, atol=1e-13)
    lam, vectors = np.linalg.eigh(g)
    assert lam[-1] == pytest.approx(1)
    assert lam[0] == pytest.approx(float(smallest))
    w = np.linalg.cholesky(g).T @ ((vectors/np.sqrt(lam)) @ vectors.T)
    perm = eye[[labels.index(word[2:]+word[:2]) for word in labels]]
    direct = direct_panel(base, end, 2, 2)
    np.testing.assert_allclose(w @ perm @ w.T, direct, atol=2e-13)
    assert np.linalg.norm(perm-direct) > 1


def test_incompatible_interfaces():
    with pytest.raises(ValueError):
        sp.factor_panel((1,), (2,), ((1, 1),), ((1, 1),))
    with pytest.raises(ValueError):
        sp.factor_panel((), (2,), ((2, -1),), ())
