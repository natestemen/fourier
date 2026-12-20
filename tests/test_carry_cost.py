"""Checks for the growing-height resource argument in carry-cost.md."""
from collections import Counter
from itertools import product
from math import comb

import numpy as np
import pytest

from experiments.higher_carry import Local, increment, inverse_power, partition
from experiments.spin_phase import gamma


class RawLocal(Local):
    """Delay both normalizations until the final cross Gram.

    The exact branch scalar in the highest rotor can be omitted. Use its
    radical numerator to check that no absolute constants survive.
    """

    def polar(self, columns):
        return columns

    def _highest(self, t):
        x = self.top[t]
        rotor = self.eye
        if x:
            rotor = (np.sqrt(x+1)+np.sqrt(x))*self.eye + self.z @ self.diagonal[t]
        return self.project({(t, ()): rotor}, increment(self.top, t), 'joint')


@pytest.mark.parametrize("shape,mu", [
    ((3, 0, 0), (3, 1, 0)),       # new diagonal
    ((4, 2, 1), (4, 2, 2)),       # singular blocks
    ((5, 3, 1), (5, 3, 2)),       # repeated copies at the same weight
    ((6, 3, 2), (4, 4, 4)),       # rectangle
    ((8, 6, 4, 2), (8, 6, 5, 2)),
])
def test_flattened_polar(shape, mu):
    count = sum(bool(x) for x in shape)
    axes = gamma(count+2)
    p = len(shape)
    assert partition(shape, strict=True) and len(mu) == p
    model = Local(shape, axes[:count], axes[count])
    raw = RawLocal(shape, axes[:count], axes[count])
    src, dst, u, a, b = model.step(mu)
    left, right, cross, ga, gb = raw.step(mu)
    assert (left, right) == (src, dst)
    assert u.size
    x, y = (inverse_power(g, -0.5) for g in (ga, gb))
    np.testing.assert_allclose(y @ cross @ x, u, atol=2e-9)
    np.testing.assert_allclose(x @ ga @ x, a, atol=2e-9)
    np.testing.assert_allclose(y @ gb @ y, b, atol=2e-9)


def weighted_count(p, height):
    counts = [1]+[0]*height
    for d in range(1, p):
        for _ in range(4*(p-d)):
            for t in range(d, height+1):
                counts[t] += counts[t-d]
    return counts


def test_weighted_count_matches_direct_enumeration():
    for p, h in [(2, 5), (3, 2)]:
        distances = [abs(i-j) for i in range(p) for j in range(p) if i != j]*2
        totals = Counter(sum(a*d for a, d in zip(mults, distances, strict=True))
                         for mults in product(*(range(1+h//d) for d in distances)))
        assert [totals[i] for i in range(h+1)] == weighted_count(p, h)


@pytest.mark.parametrize("p", [2, 3, 4, 8, 15])
def test_weighted_bound(p):
    h = 2*(comb(p+1, 3)+p)
    z = np.exp(-1/p)
    estimate = -h*np.log(z)-sum(4*(p-d)*np.log1p(-z**d) for d in range(1, p))
    assert np.log(float(sum(weighted_count(p, h)))) <= estimate <= 8*p*p


def test_inverse_roots_annihilate_null_spectrum_after_support_projection():
    # Powers of two allow the diagonal kernel to be represented exactly.
    diag = np.array([1., 0., 2.**-58, 2.**-15])
    gram = np.diag(diag)
    support = np.diag(diag > 0)
    x = np.eye(4)
    for _ in range(72):
        x = x @ (3*np.eye(4)-gram @ x @ x)/2
    assert x[1, 1] > 1.e10
    expected = np.diag([1., 0., 2.**29, 2.**7.5])
    np.testing.assert_allclose(support @ x, expected, atol=1e-10)
