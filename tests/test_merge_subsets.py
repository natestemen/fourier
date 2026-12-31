"""Balanced local unitaries, the fused addition weight and exterior interpolation."""
from fractions import Fraction
from math import comb, factorial, prod, sqrt

import numpy as np
import pytest

from experiments import frame_algebraic as fa, merge_angular as ma
from experiments import merge_flow as mf, merge_pulse_bound as mp, square_recoupling as sr


def marks_first(k, y):
    g = [j-1 for j in fa.representative(k, k, y)]
    return tuple((g[(i+k) % (2*k)]+k) % (2*k) for i in range(2*k))


@pytest.mark.parametrize("k", [1, 2, 3])
def test_positive_output_suffixes(k):
    u = mf.rank_polar(k, 1/sqrt(k))
    for h in range(k+1):
        columns = [len(x) == k-h for x in fa.rooks(k)]
        for lam in sr.shapes(k-h):
            total = (k+h,)+lam
            for a, b in ma.margin_pairs(k, lam):
                got = u[:, columns] @ ma.carrier(k, lam, a, b)
                expected = []
                for y in fa.rooks(k):
                    vol = factorial(k)*fa.falling(k, k-len(y))
                    out = mp.outgoing(marks_first(k, y), b, a, total)
                    expected.append(sqrt(vol)*out.ravel())
                np.testing.assert_allclose(got, expected, atol=2e-11)


@pytest.mark.parametrize("k", [2, 3, 4])
def test_fused_raw_addition_weight(k):
    s, cap = 1.7, k
    u = mf.rank_polar(k, 1/sqrt(k))
    dual = np.linalg.inv(mf.incidence(k, 1/sqrt(k)).T)
    sizes = np.array([len(x) for x in fa.rooks(k)])
    for h in range(k+1):
        n = k-h
        for lam in sr.shapes(n):
            content = prod((k+h+i)/(k+h+i-row) for i, row in enumerate(lam, 1))
            phi = sqrt(content/s*fa.falling(k+h, 2*h))/(k+cap)**h
            for a, b in ma.margin_pairs(k, lam):
                source = ma.carrier(k, lam, a, b)
                expected = phi*u[:, sizes == n] @ source
                got = np.zeros_like(expected)
                g = sqrt(prod((k+h-x)/(k+cap) for shape in (a, b)
                              for x in ma.difference(shape, lam))/s)
                for j in range(h+1):
                    raw = np.array([[set(x) <= set(y) for x in ma.labels(k, n)]
                                    for y in ma.labels(k, k-j)]) @ source
                    for mu in sr.shapes(k-j):
                        if (a,b) not in ma.margin_pairs(k, mu):
                            continue
                        if any(i >= len(mu) or m > mu[i] for i, m in enumerate(lam)):
                            continue
                        v = ma.carrier(k, mu, a, b)
                        proj = v @ (v.T @ raw)
                        factor = sqrt(fa.falling(k-j, h-j))
                        factor /= prod(k+h-x for x in ma.difference(mu, lam))
                        got += g*factor*dual[:, sizes == k-j] @ proj
                np.testing.assert_allclose(got, expected, atol=2e-11)


@pytest.mark.parametrize("h,j,r,a,v,u", [(4,1,5,0,3,1), (4,0,3,1,6,2),
                                        (3,1,3,2,4,4), (4,3,3,0,4,4),
                                        (3,1,4,1,5,0), (3,3,6,0,2,1)])
def test_interpolation_with_old_and_new_deletions(h,j,r,a,v,u):
    k, cap = 80, 7
    c = h-j
    t = r-j-a+u
    q = h+t-r
    def term(K):
        num = comb(k-h-t, k-K)
        den = comb(k-h, k-K)*comb(k-r, k-K)
        square = Fraction(num**2*fa.falling(K-j, c), den*fa.falling(K-j, r-j))
        expected = Fraction(factorial(k-r), factorial(k-h))
        expected *= Fraction(fa.falling(K-r,q), fa.falling(k-r,q))**2
        assert square == expected
        return Fraction(fa.falling(K-r,q), (K+cap)**(c+v))
    nodes = {Fraction(1,K+cap):term(K) for K in range(7,7+c+v+1)}
    x = Fraction(1,k+cap)
    assert sum(val*prod((x-z)/(y-z) for z in nodes if z != y)
               for y,val in nodes.items()) == term(k)


@pytest.mark.parametrize("m", [2, 5, 10, 50, 128])
def test_rounded_half_square_weights(m):
    radius = 32*m**3*(1+m.bit_length())
    nodes = [radius/((4*radius+(2*i-1)**2-1)//(2*i-1)**2) for i in range(1,m+1)]
    weights = [abs(prod(z/(y-z) for z in nodes if z != y)) for y in nodes]
    assert sum(weights) < 5*(1+np.log(m))


def _one_addition_column(k, K, r, cap):
    """Three linear JM factors, one edge addition and r subsequent deletions."""
    from collections import defaultdict
    from itertools import combinations

    out = defaultdict(float)
    e = k-K
    norm = sqrt(K/(fa.falling(K, r)*comb(k-1,e)*comb(k-r,e)))/(K+cap)
    for active in combinations(range(k-1), K-1):
        # In the first two factors the last position is a hole. After
        # pairing the two holes it is the newly added edge.
        def action(labels):
            yield labels, 1+(1-cap)/(K+cap)
            for i in active:
                data = list(labels)
                data[-1], data[i] = data[i], data[-1]
                yield data, -1/(K+cap)
        for left, f in action(range(k)):
            for right, g in action(range(k)):
                for updated, c in action(right):
                    for deleted in combinations(active+(k-1,), r):
                        y = tuple(sorted((left[i],updated[i]) for i in range(k)
                                         if i not in deleted))
                        out[y] += norm*f*g*c
    return out


@pytest.mark.parametrize("r", [0, 1, 2])
def test_complete_columns_of_linear_polynomial_proxy(r):
    k, cap = 7, 2
    direct = _one_addition_column(k, k, r, cap)
    sizes = range(2, k)
    nodes = [1/(K+cap) for K in sizes]
    approx = {}
    for K, y in zip(sizes, nodes, strict=True):
        coeff = prod((1/(k+cap)-z)/(y-z) for z in nodes if z != y)
        for key, value in _one_addition_column(k, K, r, cap).items():
            approx[key] = approx.get(key, 0.)+coeff*value
    err = max(abs(direct.get(key, 0.)-approx.get(key, 0.))
              for key in set(approx) | set(direct))
    assert err < 1e-11
