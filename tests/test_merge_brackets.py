"""Independent word checks on matching-space sums and commutators."""
from math import comb, factorial

import numpy as np
import pytest
from mpmath import mp

from experiments.merge_brackets import double_order
from experiments.merge_sweep import generators


def _exp(a, degree, d=1):
    out = np.zeros((degree+1, *a.shape))
    for j in range(degree//d+1):
        out[d*j] = np.linalg.matrix_power(a, j)/factorial(j)
    return out


def _mul(left, right):
    # Truncated series with matrix coefficients.
    return np.array([sum(left[:j+1] @ right[j::-1]) for j in range(len(left))])


def _pow(v, n):
    out = _exp(v[0]*0, len(v)-1)
    while n:
        if n % 2:
            out = _mul(out, v)
        v = _mul(v, v)
        n //= 2
    return out


@pytest.mark.parametrize("b,d,q", [(4, 1, 8), (3, 2, 32)])
def test_doubled_matching_word(b, d, q):
    a, c = generators(2, [(0,), (1,)])
    degree = 2*b+2
    if d == 1:
        alpha = 1/(2-2**(1/3))
        word = [scale*g for scale in (alpha, 1-2*alpha, alpha) for g in (a/2, c, a/2)]
        target = a+c
    else:
        word = [sign*g/np.sqrt(2) for sign in (1, -1) for g in (a, c, -a, -c)]
        target = a @ c-c @ a
    exact = _exp(target, degree, d)
    v = _exp(a*0, degree)
    for g in word:
        v = _mul(v, _exp(g, degree))
    np.testing.assert_allclose(v[:b+1], exact[:b+1], atol=1e-13)
    assert np.linalg.norm(v[b+1]-exact[b+1]) > 1e-4

    out = _exp(a*0, degree)
    for sign, u, n in double_order(b, d, q):
        scaled = v*float(u)**np.arange(degree+1)[:, None, None]
        if sign == -1:
            scaled = scaled.transpose(0, 2, 1)
        out = _mul(out, _pow(scaled, n))
    np.testing.assert_allclose(out[:-1], exact[:-1], atol=3e-12, rtol=0)


@pytest.mark.parametrize("b,d,q", [(3, 2, 2**60), (4, 1, 2**60), (7, 2, 32)])
@pytest.mark.parametrize("rescale", [False, True])
def test_all_offsets_from_emitted_pulses(b, d, q, rescale):
    # Recover the exact right offsets by traversing the product backwards.
    with mp.workdps(240):
        pulses = double_order(b, d, q, rescale=rescale)
        if rescale:
            assert sum(n for _, _, n in pulses) == 1+5*(b+1)*(b//d+1)
            pulses = [(sign, u/q, n) for sign, u, n in pulses]
        powers = range(b+1, 2*b+2)
        offsets = range(b//d+1)
        residual = {(j, l): mp.mpf(0) for j in powers for l in offsets}
        x = mp.mpf(0)
        for sign, u, n in reversed(pulses[1:]):
            assert n == 1
            if sign < 0:
                x -= u**d
            for j, l in residual:
                residual[j, l] += sign*u**j*x**l
            if sign > 0:
                x += u**d
        assert abs(x) < mp.mpf("1e-110")
        _, u, n = pulses[0]
        assert abs(n*u**d*(q**d if rescale else 1)-1) < mp.mpf("1e-110")
        # Discrete summation by Bernoulli polynomials, independent of the solver.
        for (j, l), value in residual.items():
            total = sum(comb(l+1, r)*mp.bernoulli(r)*n**(l+1-r)
                        for r in range(l+1))/(l+1)
            baseline = total*u**(j+d*l)
            assert abs(value+baseline) < mp.mpf("1e-33")*n/q**(b+1)
