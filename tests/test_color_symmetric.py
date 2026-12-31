"""Check the scalar message construction and the scaled binomial convolution."""

from fractions import Fraction
from itertools import permutations, product
from math import comb, factorial, prod, sqrt

import numpy as np
import pytest

from experiments.color_flag import spin_row, suffix_moment
from experiments.color_symmetric import (
    active_tiles, count_row, finite_kernel, log_binomial_convolution, log_finite_convolution,
    log_kernel, messages, monotone_argmax,
)


@pytest.mark.parametrize('theta,t,d,old', [
    ((7, 4, 0), 3, 0, (3, 3)),
    ((9, 6, 3, 0), 6, 3, (0, 4, 5)),
    ((10, 8, 6, 4, 2, 0), 4, 2, (2, 2, 2, 2, 2)),
    ((5, 2, 0), 5, 5, (0, 0)),
])
def test_signed_messages(theta, t, d, old):
    u = t-d
    expected = {}
    for r in product(range(u+1), repeat=len(old)):
        if sum(r) > u:
            continue
        mass = suffix_moment(theta, r) * Fraction(factorial(u), factorial(u-sum(r)))
        for n, k in zip(old, r, strict=True):
            mass *= Fraction(comb(n+k, k), factorial(k))
        expected[r] = mass
    norm2 = sum(expected.values())
    row = count_row(theta, t, d, old)
    assert row.keys() == expected.keys()
    for r, v in expected.items():
        assert abs(row[r]-(-1)**sum(r)*sqrt(v/norm2)) < 2.e-14


@pytest.mark.parametrize('gap,t,d', [(2, 4, 2), (37, 37, 0), (301, 172, 51)])
def test_reduces_to_spin(gap, t, d):
    u = t-d
    row = count_row((gap, 0), t, d, (u,))
    np.testing.assert_allclose(list(row.values()), spin_row(gap, u), atol=1.e-13)


def test_overlapping_tiles_domain():
    assert len(messages((6, 3, 0), 6, 3, (3, 3))) == 2
    with pytest.raises(ValueError, match="horizontal strip"):
        messages((7, 3, 0), 6, 2, (4, 4))


@pytest.mark.parametrize("t,d,old", [(2, 0, (1, 3)), (2, 1, (0, 2))])
def test_ordinary_tensor_column(t, d, old):
    """Equation (15) using actual letter replacements, including a wedge."""
    q = 3
    theta = (2*(t-d), t-d, 0)
    wedge = np.zeros((q,)*q)
    for perm in permutations(range(q)):
        wedge[perm] = prod(1 if perm[i] < perm[j] else -1
                           for i in range(q) for j in range(i+1, q))/sqrt(factorial(q))

    def column(occupation):
        x = np.zeros((q,)*sum(occupation))
        letters = tuple(i for i, count in enumerate(occupation) for _ in range(count))
        for word in permutations(letters):
            x[word] = 1.
        x /= np.linalg.norm(x)
        for _ in range(d):
            x = np.tensordot(wedge, x, axes=0)
        return x

    def raise_one(x, i):
        y = np.zeros_like(x)
        for axis in range(x.ndim):
            np.moveaxis(y, axis, 0)[i] += np.moveaxis(x, axis, 0)[-1]
        return y

    original = column(old+(t-d,))
    row = count_row(theta, t, d, old)
    for r, amplitude in row.items():
        x = original
        for i, count in enumerate(r):
            for j in range(1, count+1):
                x = raise_one(x, i)/j
        x = x*((-1)**sum(r)*sqrt(suffix_moment(theta, r))*row[(0, 0)])
        out = tuple(n+j for n, j in zip(old, r, strict=True))+(t-d-sum(r),)
        np.testing.assert_allclose(x, amplitude*column(out), atol=1.e-13)


@pytest.mark.parametrize("n", [0, 1, 125, 10**6])
def test_scaled_convolution(n):
    values = np.random.default_rng(42).uniform(-3000., 3000., size=513)
    kernel = log_kernel(n, len(values))
    expected = [np.logaddexp.reduce(values[:k+1]+kernel[k::-1]) for k in range(len(values))]
    np.testing.assert_allclose(log_binomial_convolution(values, n), expected,
                               atol=1.e-10, rtol=0)


def test_pruning_on_long_vector():
    size, n, margin = 19457, 10**6, 12
    values = np.arange(size)*np.log1p(n/10_240.5)
    kernel = log_kernel(n, size)
    pivots = monotone_argmax(values, kernel)
    assert np.all(pivots[1:] >= pivots[:-1])
    kept = [(k0, k1, j0, j1, r) for k0, k1, j0, j1, r, pruned
            in active_tiles(pivots, n, margin) if pruned]
    assert kept
    has_pruned = False
    for k in (12_400, 15_123, 16_384, 18_935):
        scores = values[:k+1]+kernel[k::-1]
        assert abs(max(scores)-scores[pivots[k]]) < 1.e-10
        for octave in {r for *_, r in kept}:
            covered = np.zeros(k+1, dtype=bool)
            for k0, k1, j0, j1, r in kept:
                if k0 <= k < k1 and r == octave:
                    covered[j0:j1] = True
            distance = k-np.arange(k+1)
            active = (distance >= octave) & (distance < 2*octave)
            near = active & (scores >= max(scores)-margin)
            assert np.all(covered[near])
            has_pruned |= bool(np.any(near) and np.any(active & ~covered))
    assert has_pruned


@pytest.mark.parametrize("n", [0, 31, 200, 537])
def test_scaled_finite_convolution(n):
    x = np.random.default_rng(532).uniform(-3100., 3100., size=191)
    expected = np.full(len(x)+n, -np.inf)
    for r, log_b in enumerate(finite_kernel(n)):
        target = expected[r:r+len(x)]
        target[:] = np.logaddexp(target, x+log_b)
    np.testing.assert_allclose(log_finite_convolution(x, n), expected, atol=1.e-10, rtol=0)


@pytest.mark.parametrize("theta,t,d,old", [
    ((6, 3, 0), 6, 9, (3, 3)),
    ((12, 9, 6, 3, 0), 12, 15, (7, 0, 3, 2)),
    ((6, 4, 2, 0), 8, 10, (6, 0, 0)),
])
def test_dual_messages(theta, t, d, old):
    expected = {}
    u = d-t
    for r in product(*(range(n+1) for n in old)):
        mass = suffix_moment(theta, r)*Fraction(factorial(u+sum(r)), factorial(u))
        for n, k in zip(old, r, strict=True):
            mass *= Fraction(comb(n, k), factorial(k))
        expected[r] = mass
    norm2 = sum(expected.values())
    row = count_row(theta, t, d, old)
    assert row.keys() == expected.keys()
    for r, v in expected.items():
        assert abs(row[r]-sqrt(v/norm2)) < 2.e-14


def test_hodge_phase_on_column_reading_tensor():
    """Three height-two columns in U(3), with one hole of each name."""
    wedge = np.zeros((3, 3, 3))
    for hole, i, j in permutations(range(3)):
        wedge[hole, i, j] = (-1)**hole*(1 if i < j else -1)/sqrt(2)

    def column(counts):
        letters = tuple(i for i, count in enumerate(counts) for _ in range(count))
        x = np.zeros((3,)*6)
        for i, j, k in permutations(letters):
            x += np.einsum('ab,cd,ef->abcdef', wedge[i], wedge[j], wedge[k])
        return x/np.linalg.norm(x)

    theta = (2, 1, 0)
    row = count_row(theta, 2, 3, (1, 1))
    for r, amplitude in row.items():
        x = column((1, 1, 1))
        for i, count in enumerate(r):
            if count:
                y = np.zeros_like(x)
                for axis in range(6):
                    np.moveaxis(y, axis, 0)[i] += np.moveaxis(x, axis, 0)[2]
                x = y
        x *= (-1)**sum(r)*sqrt(suffix_moment(theta, r))*row[(0, 0)]
        out = (1-r[0], 1-r[1], 1+sum(r))
        np.testing.assert_allclose(x, amplitude*column(out), atol=1.e-13)
