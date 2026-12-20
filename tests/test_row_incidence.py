"""Moment checks of the multicolor loss using a residual determinant tensor."""
from collections import Counter
from functools import cache
from itertools import permutations
from math import prod, sqrt

import numpy as np
import pytest

from experiments.triangular_gauge import determinant


def x0(v):
    """Apply [[E,Q],[Q,-E]] with transposed color indices, using blade masks."""
    result = Counter()
    for (odd, j, word, mask), value in v.items():
        for k, i in enumerate(word):
            # Changing old site i to j and the extra color j to i.
            out = word[:k]+(j,)+word[k+1:]
            result[odd, i, out, mask] += -value if odd else value
            bit = 1 << k
            sign = (-1)**(mask & (bit-1)).bit_count()
            result[1-odd, i, out, mask ^ bit] += sign*value
    return {key: v for key, v in result.items() if v}


def dot(a, b):
    # Increasing blades are orthonormal in normalized trace, including
    # when the active sites occupy only part of the ambient even spin.
    return sum(v*b.get(k, 0) for k, v in a.items())


@cache
def measure(q, d):
    r, w = d+1, q-1
    # After spin trace the moments commute with ordinary permutations of
    # the residual sites, hence one determinant vector suffices.
    v = {(1, 0, word, 0): z for (word, _), z in determinant(r, w).items()}
    powers = [v]
    for _ in range(r):
        powers.append(x0(powers[-1]))
    nodes = np.array([sign*sqrt(x*(x+1)) for x in range(w+r-1, w-r, -2)
                      for sign in (1, -1)])
    moments = np.array([dot(powers[k//2], powers[k-k//2])/dot(v, v)
                        for k in range(2*r+1)])
    vandermonde = nodes[None, :]**np.arange(2*r+1)[:, None]
    mass = np.linalg.solve(vandermonde[:-1], moments[:-1])
    np.testing.assert_allclose(vandermonde @ mass, moments, atol=1e-9)
    assert min(mass) > -1e-11
    assert moments[1] == -w
    assert moments[2] == w*(q+d)
    return nodes, mass


def probability(q, j, d):
    x, mass = measure(q, d)
    s = q+j
    return float(mass @ (s*(s+1+x)/(s*(s+1)-x*x)))


def product_loss(q, j, d):
    s = q+j
    c = s*(s+1)
    ratio = prod((c-x*(x-1))/(c-x*(x+1)) for x in range(q+d-1, q-d-2, -2))
    return (ratio-1)*(j-d)/(2*(d+1))


@pytest.mark.parametrize('q,j', [(3, 1), (4, 2), (6, 2), (15, 12)])
def test_two_color_filter(q, j):
    assert 1-probability(q, j, 0) == pytest.approx(j*(q-1)/((2*q+j)*(j+1)))


@pytest.mark.parametrize('q,d', [(3, 0), (3, 1), (4, 1), (4, 2), (6, 1)])
def test_full_row_and_missing_colors(q, d):
    assert probability(q, d, d) == pytest.approx(1)
    for j in range(d+1, q-1):
        s, s0 = q+j, q+d
        loss = 1-probability(q, j, d)
        assert loss >= (j-d)*(q-1)/(s*(s+1))
        assert loss == pytest.approx(product_loss(q, j, d))
        x, mass = measure(q, d)
        numerator = x*x*((s+1+x)*(s0+1+x)-x)
        denominator = (s*(s+1)-x*x)*(s0*(s0+1)-x*x)
        assert loss == pytest.approx((s-s0)/(s+1)*(mass @ (numerator/denominator)))


def test_moments_are_scalar_on_determinants_with_all_spin_inputs():
    # Check as exact Clifford expansions, before any spin trace. Take a
    # product of three wedges on input and all site permutations on output.
    v = {(1, 0, word, 0): z for (word, _), z in determinant(2, 3).items()}
    basis = {word: z for (_, _, word, _), z in v.items()}
    bra = [{tuple(w[k] for k in pi): z for w, z in basis.items()}
           for pi in permutations(range(6))]
    # The first update of (7) at x=(4,2) gives u=(20,14),
    # tr(A_1)/2=(4*20+2*14)/2=54 and tr(U_2)/2=5*54.
    expected = (1, -3, 15, -54, 270)
    for k, target in enumerate(expected):
        for test in bra:
            result = Counter()
            for (odd, j, word, mask), value in v.items():
                if j == 0 and (odd or not k % 2):
                    result[odd, mask] += test.get(word, 0)*value
            assert result == Counter({(1, 0): target*dot(test, basis)})
        v = x0(v)
