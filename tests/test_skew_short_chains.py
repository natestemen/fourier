"""Small checks for docs/qft/induction/skew-short-chains.md. No quantum oracle is used."""

from cmath import exp, log
from fractions import Fraction as F
from itertools import combinations
from math import atan2, comb, pi, prod
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from skew_batch import exact_weight, intervals  # noqa: E402


def subsets(d):
    for k in range(1, len(d)+1):
        yield from combinations(d, k)


def product_at(d, z):
    return prod(1-1/(z-x) for x in d)


@pytest.mark.parametrize("d", [(0,), (0, 2, 5, 8), (-3, -2, -1, 1, 2), (1, 3, 4, 7, 8, 10)])
def test_compensator_and_argument_gap(d):
    w = max(r-l+1 for l, r in intervals(d))+1
    height = 4*w
    for a in d:
        z = a+1j*height
        for u in subsets(d):
            rates = {x: float(exact_weight(u, x)) for x in u}
            p = product_at(u, z)
            jumps = {x: -log(1-1/(z-x)) for x in u}
            ell = -sum(jumps.values())
            assert abs(exp(ell)-p) < 1e-12
            assert 0 <= ell.imag <= pi-1/(4*w)
            assert abs(ell.imag-sum(atan2(height, a-x-1)-atan2(height, a-x)
                                    for x in u)) < 1e-12
            assert abs(1-p-sum(rates[x]/(z-x) for x in u)) < 1e-12
            drift = sum(rates[x]*jumps[x] for x in u)
            variance = sum(rates[x]*abs(jumps[x])**2 for x in u)
            assert abs(drift-(1-p)) <= p.imag/height+1e-14
            assert variance <= 4*p.imag/height+1e-14
            for x in u:
                assert abs(product_at(set(u)-{x}, z)-p*exp(jumps[x])) < 1e-12
                if x == a:
                    assert rates[x] <= height*p.imag+1e-14


def common_descent(p, q, lo, hi):
    """Probability that two full descents exit at the same leaf."""
    if hi-lo == 1:
        return F(1)
    mid = (lo+hi)//2
    a, b = sum(p[lo:mid])/sum(p[lo:hi]), sum(q[lo:mid])/sum(q[lo:hi])
    shared_left = min(a, b)
    shared_right = 1-max(a, b)
    result = F(0)
    if shared_left:
        result += shared_left*common_descent(p, q, lo, mid)
    if shared_right:
        result += shared_right*common_descent(p, q, mid, hi)
    return result


@pytest.mark.parametrize("d", [(0, 1, 2, 3, 4), (0, 2, 4, 6, 7), (1, 3, 4, 5, 7)])
def test_coupling_for_all_pairs_of_subsets(d):
    laws = {u: tuple(exact_weight(u, x)/len(u) for x in range(8)) for u in subsets(d)}
    harmonic = sum(F(1, j) for j in range(1, len(d)+1))
    for u, p in laws.items():
        for v, q in laws.items():
            tv = sum(abs(a-b) for a, b in zip(p, q, strict=True))/2
            assert 1-common_descent(p, q, 0, 8) <= 4*3*tv
            assert tv <= (2+2*harmonic)*len(set(u)^set(v))*max(p)


@pytest.mark.parametrize("d", [(-4, -3, -2, 2, 3, 6), (0, 2, 4, 6), (1, 2, 3, 4, 5)])
def test_batched_half_integer_cut_quadrature(d):
    # Lagrange basis integrals on [0,1], using polynomial coefficients.
    degree = 7
    nodes = np.arange(degree+1)/degree
    weights = []
    for j, node in enumerate(nodes):
        roots = np.delete(nodes, j)
        poly = np.polynomial.Polynomial.fromroots(roots).integ()
        weights.append((poly(1)-poly(0))/prod(node-roots))
    widths = np.exp2(np.arange(-36, 39))[:, None, None]/32
    abscissas = widths*(32+np.arange(32)[None, :, None]+nodes)
    weighted = widths*np.array(weights)
    for i in range(min(d)-1, max(d)+1):
        z = i+0.5+1j*abscissas
        # Keep the low-order part of 1-P when Im(z) is very large.
        difference = 0
        for x in d:
            difference = difference+(1-difference)/(z-x)
        estimate = len(d)/2+np.sum(weighted*difference.real)/pi
        actual = sum(exact_weight(d, x) for x in d if x <= i)
        assert abs(estimate-float(actual)) < 1e-9


@pytest.mark.parametrize("d", [(0, 1, 2, 5), (1, 3, 4, 5, 7), (0, 2, 4, 6, 8)])
def test_finite_sequential_binary_tapes(d):
    """Count raw tape prefixes for each word by exact interval lengths."""
    width = 64
    depth = max(d).bit_length()

    def law(u):
        if not u:
            return {(): 1}
        weights = [exact_weight(u, x) for x in range(1 << depth)]
        result = {}
        for x in u:
            if not weights[x]:
                continue
            lo, hi, tapes = 0, len(weights), 1
            for _ in range(depth):
                mid = (lo+hi)//2
                threshold = round(width*sum(weights[lo:mid])/sum(weights[lo:hi]))
                if x < mid:
                    tapes *= threshold
                    hi = mid
                else:
                    tapes *= width-threshold
                    lo = mid
            assert tapes > 0
            for suffix, count in law(tuple(y for y in u if y != x)).items():
                result[(x,)+suffix] = tapes*count
        assert sum(result.values()) == width**(depth*len(u))
        return result

    words = law(d)
    expected = 1
    length = 0
    for l, r in intervals(d):
        length += r-l+1
        expected *= comb(length, r-l+1)
    assert len(words) == expected
