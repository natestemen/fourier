"""Exact color multiplicities and first-hit moments for the balanced staircase."""

from collections import Counter
from fractions import Fraction
from itertools import permutations, product
from math import comb, factorial, prod

import pytest
import sympy as sp

from fourier.diagrams import partitions


def _alternant(shape):
    """Signed coefficient tests after multiplying by the Vandermonde."""
    for perm in permutations(range(len(shape))):
        degrees = tuple(a + p - i for i, (a, p) in enumerate(zip(shape, perm)))
        if min(degrees) < 0:
            continue
        parity = sum(x > y for i, x in enumerate(perm) for y in perm[i+1:])
        yield (-1)**parity, degrees


def _character(shape, cycles):
    """Extract a Schur coefficient of the power-sum product."""
    weights = {(0,)*len(shape): 1}
    for length in cycles:
        new = Counter()
        for weight, count in weights.items():
            for i in range(len(shape)):
                updated = weight[:i]+(weight[i]+length,)+weight[i+1:]
                new[updated] += count
        weights = new
    return sum(sign*weights[degrees] for sign, degrees in _alternant(shape))


def _hom_dimension(beta, alpha, b):
    result = Fraction()
    for mu in partitions(sum(beta)):
        denominator = prod(j**a * factorial(a) for j, a in Counter(mu).items())
        trace = _character(beta, mu)*_character(alpha, mu)*b**len(mu)
        result += Fraction(trace, denominator)
    return result


def _wedge_dimension(t, q, b):
    """Independent determinant coefficient in the exterior character."""
    result = 0
    for sign_v, rows in _alternant((q//2,)*(2*t)):
        # For each row choose occupations by H column. A site has b colors.
        weights = {(0,)*t: 1}
        for target in rows:
            new = Counter()
            for row in product(range(b+1), repeat=t):
                if sum(row) != target:
                    continue
                ways = prod(comb(b, j) for j in row)
                for old, count in weights.items():
                    updated = tuple(a+j for a, j in zip(old, row))
                    new[updated] += count*ways
            weights = new
        for sign_h, cols in _alternant((q,)*t):
            result += sign_h*sign_v*weights[cols]
    return result


@pytest.mark.parametrize("k,t", [(4, 1), (8, 1), (4, 2)])
def test_colored_determinant_multiplicity(k, t):
    q = k*t
    beta, alpha = (2*t,)*(q//2), (q,)*t
    for b in (k//2-1, k//2, k//2+1, k):
        dim = _hom_dimension(beta, alpha, b)
        assert dim == _wedge_dimension(t, q, b)
        if b <= k//2:
            assert dim == int(b == k//2)
        else:
            assert dim > 1


def test_first_count_on_two_copies():
    # Rational seminormal basis on the skew diagram (4,3,2,1)/(3,2,1).
    # Diagonal similarity to Young orthogonal form preserves moments.
    words = list(permutations(range(1, 5)))
    generators = []
    for i in range(3):
        matrix = sp.zeros(24)
        for j, w in enumerate(words):
            swap = w[:i]+(w[i+1], w[i])+w[i+2:]
            axial = 2*(w[i]-w[i+1])
            matrix[j, j] = sp.Rational(1, axial)
            matrix[j, words.index(swap)] = 1+matrix[j, j]
        generators.append(matrix)
    a, b, c = generators
    total = a+b+c+a*b*a+b*c*b+a*b*c*b*a
    eye = sp.eye(24)
    index = (eye-a)*(eye-c)*(total+2*eye)*(total+6*eye)/48
    assert index**2 == index and index.trace() == 2
    observable = sp.diag(*(sp.Rational(4, 2*w[-1]-1) for w in words))
    compressed = index*observable*index
    assert compressed.trace() == sp.Rational(16, 5)
    assert (compressed**2).trace() == sp.Rational(902, 175)
    assert (compressed-8*index/5)**2 == 3*index/175
