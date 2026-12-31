"""Compare the fused determinant with physical polar columns and rank incidence."""
from fractions import Fraction
from math import sqrt

import numpy as np
import pytest

from experiments import merge_angular as ma, merge_determinant as md
from experiments import merge_flow as mf, square_recoupling as sr


@pytest.mark.parametrize("k", [1, 2, 3, 4])
@pytest.mark.parametrize("excess", [0, 1, 10])
def test_all_physical_carriers_and_signs(k, excess):
    p = k+excess
    u = mf.rank_polar(k, 1/sqrt(p))
    sizes = np.array([len(x) for x in mf.rooks(k)])
    for a in sr.shapes(k):
        for b in sr.shapes(k):
            labels = md.channels(a, b)
            vectors = {s: ma.carrier(k, s, a, b) for s in labels}
            for lam in labels:
                actual = u[:, sizes == sum(lam)] @ vectors[lam]
                expected = np.zeros_like(actual)
                for nu in labels:
                    expected[sizes == sum(nu)] += md.entry(lam, nu, a, b, p)*vectors[nu]
                np.testing.assert_allclose(actual, expected, atol=4e-12)


@pytest.mark.parametrize("a,b", [((8,), (8,)), ((5,3,1), (5,3,1)),
                                  ((6,4,2,1), (6,3,2,2)),
                                  ((6,3,2,1), (5,4,3))])
def test_larger_exact_column_norms_and_orthogonality(a, b):
    labels = md.channels(a, b)
    assert len(labels) > 1
    cols = []
    for lam in labels:
        parts = [md.entry_parts(lam, nu, a, b) for nu in labels]
        assert sum(d*d*p for d, p in parts) == Fraction(1)
        for nu, (d, p) in zip(labels, parts, strict=True):
            e, q = md.opposite_parts(lam, nu, a, b)
            assert d*e >= 0 and d*d*p == e*e*q
        for previous in cols:
            # Squared prefactors split as row times column. Clear the
            # constant column ratio to take an exact rational inner product.
            pairs = list(zip(parts, previous, strict=True))
            assert len({p/q for (_, p), (_, q) in pairs}) == 1
            assert sum(d*e*p for (d, p), (e, _) in pairs) == 0
        cols.append(parts)


@pytest.mark.parametrize("p", [13, 14, 30])
def test_distinct_margins_with_two_expansions(p):
    a, b = (6,4,2,1), (6,3,2,2)
    for lam in md.channels(a, b):
        for nu in md.channels(a, b):
            d, w = md.entry_parts(lam, nu, a, b, p)
            e, v = md.opposite_parts(lam, nu, a, b, p)
            assert d*e >= 0 and d*d*w == e*e*v


def test_trillion_term_staircase_against_opposite_expansion():
    a = tuple(range(48, 0, -1))
    lam = tuple(x-int(i % 12 != 0) for i, x in enumerate(a) if x > 1)
    nu = tuple(x-int(i % 12 != 6) for i, x in enumerate(a) if x > 1)
    d, w = md.entry_parts(lam, nu, a, a)
    e, v = md.opposite_parts(lam, nu, a, a)
    assert d > 0 and e > 0 and d*d*w == e*e*v
    assert sqrt(d*d*w) == pytest.approx(4.78411458641255e-9, rel=2e-14, abs=0)


def test_trillion_terms_in_both_directions():
    a = tuple(range(84, 0, -1))
    lam = tuple(x-int(i > 42) for i, x in enumerate(a, 1) if x > 1)
    nu = tuple(x-int(i > 44 or i in (41, 42)) for i, x in enumerate(a, 1) if x > 1)
    assert sum(a) == 3570 and sum(lam) == sum(nu) == 3528
    d, w = md.entry_parts(lam, nu, a, a)
    e, v = md.opposite_parts(lam, nu, a, a)
    assert d > 0 and e > 0 and d*d*w == e*e*v
    assert sqrt(d*d*w) == pytest.approx(2.316553753390914e-7, rel=2e-14, abs=0)
