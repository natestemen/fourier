"""Check the high-deficit witness without assuming path or copy preservation."""

from itertools import combinations, permutations
from math import comb, exp, log, prod, sqrt

import numpy as np
import pytest

from experiments.hecke_barrier import fourier, shapes, tableaux, trace_weight, young


def length(g):
    return sum(x > y for i, x in enumerate(g) for y in g[i+1:])


def q_integer(a, q):
    return sum(q**i for i in range(a))


def q_factorial(n, q):
    return prod(q_integer(a, q) for a in range(1, n+1))


def rectangle_coefficient(k, t):
    q = exp(2*t)
    gaussian = q_factorial(2*k, q)/q_factorial(k, q)**2
    return (-q**(k/2)*prod(1-q**i for i in range(1, k))
            / sqrt(q_integer(k+1, q)*gaussian))


@pytest.mark.parametrize("k", [2, 3, 4, 5])
@pytest.mark.parametrize("t", [-0.45, -0.12, 0., 0.14, 0.36])
def test_rectangular_velocity(k, t):
    """Sum length-weighted products by cosets, independent of crossing numbers."""
    shape = (k, k)
    words = tableaux(shape)
    row = words.index((1,)*k+(2,)*k)
    p = np.eye(len(words))[row]
    factors = [exp(t)*young(shape, i, t) for i in range(2*k-1)]
    total, weighted = p, np.zeros_like(p)
    for size in range(2, 2*k+1):
        # Minimal representatives s_l ... s_(size-1) times S_(size-1).
        part, dpart = total, weighted
        for i in range(size-2, -1, -1):
            part = factors[i] @ part
            dpart = factors[i] @ dpart
            total = total+part
            weighted = weighted+dpart+(size-1-i)*part
    scale = sqrt(trace_weight(shape, t)/q_factorial(2*k, exp(2*t)))
    expected = rectangle_coefficient(k, t)
    assert scale*total[row] == pytest.approx(0., abs=1e-10)
    assert scale*weighted[row] == pytest.approx(expected, abs=1e-10)
    assert abs(rectangle_coefficient(k, -t)) == pytest.approx(abs(expected))


def shape_labels(n):
    return [s for s in shapes(n) for _ in range(len(tableaux(s))**2)]


def positive_and_derivative(n, t):
    lengths = np.array([length(g) for g in permutations(range(n))])
    v = np.exp(t*lengths)
    v /= np.linalg.norm(v)
    return v, (lengths-(v*v) @ lengths)*v


@pytest.mark.parametrize("t", [-0.3, 0., 0.19])
def test_shifted_blocks_and_shape_support(t):
    n = 6
    v, derivative = positive_and_derivative(n, t)
    f = fourier(n, t)
    labels = shape_labels(n)
    group = np.array(list(permutations(range(n))))
    for mu in [(1, 1, 1), (2, 2), (3, 3)]:
        b = sum(mu)
        deficit = b-mu[0]
        block = list(permutations(range(b)))
        row = tuple(i for i, a in enumerate(mu, start=1) for _ in range(a))
        dim = len(tableaux(mu))
        index = shape_labels(b).index(mu)+tableaux(mu).index(row)*(dim+1)
        local_v, local_derivative = positive_and_derivative(b, t)
        z = fourier(b, t)[index]
        if b == 3:
            expected = -1/sqrt(q_factorial(b, exp(2*t))*q_factorial(b, exp(-2*t)))
        else:
            expected = rectangle_coefficient(b//2, t)
        assert z @ local_derivative == pytest.approx(expected, abs=1e-11)

        witnesses = []
        for start in range(n-b+1):
            words = group[:, start:start+b]
            orders = np.argsort(np.argsort(words, axis=1), axis=1)
            indices = [block.index(tuple(order)) for order in orders]
            w = v*(z/local_v)[indices]
            np.testing.assert_allclose(w @ w, 1., atol=1e-11)
            np.testing.assert_allclose(w @ v, 0., atol=1e-11)
            np.testing.assert_allclose(w @ derivative, expected, atol=1e-11)
            low = [n-s[0] < deficit for s in labels]
            np.testing.assert_allclose((f @ w)[low], 0., atol=1e-11)
            for i, previous in enumerate(witnesses):
                if start-i >= b:
                    np.testing.assert_allclose(w @ previous, 0., atol=1e-11)
            witnesses.append(w)
        assert np.linalg.norm((f @ derivative)[np.logical_not(low)])+1e-11 >= (
            sqrt(n//b)*abs(expected))


def test_average_untouched_projectors():
    """Average conjugates of the prefix projector on every small irreducible."""
    n = 6
    for shape in shapes(n):
        words = tableaux(shape)
        generators = [young(shape, i, 0.) for i in range(n-1)]
        for r in range(1, n+1):
            fixed = [w[:n-r] == (1,)*(n-r) for w in words]
            average = np.zeros((len(words), len(words)))
            for untouched in combinations(range(n), n-r):
                basis = np.eye(len(words))[:, fixed]
                # Move the first n-r labels to these positions in reverse order.
                for start in range(n-r-1, -1, -1):
                    for i in range(start, untouched[start]):
                        basis = generators[i] @ basis
                average += basis @ basis.T
            ratio = sum(fixed)/len(words)
            np.testing.assert_allclose(average/comb(n, r), ratio*np.eye(len(words)),
                                       atol=1e-12)
            if n-shape[0] > r:
                assert ratio == 0


def test_fixed_space_estimate_at_small_arity():
    for n in range(9, 18):
        for d in range(2, n//4+1):
            for tail in shapes(d):
                shape = (n-d,)+tail
                size = len(tableaux(shape))
                assert size >= comb(n-d, d)*len(tableaux(tail))
                for r in range(d, n//4+1):
                    fixed = sum(w[:n-r] == (1,)*(n-r) for w in tableaux(shape))
                    assert fixed <= comb(r, d)*len(tableaux(tail))
                    assert fixed/size <= (2*r/n)**d


def test_hook_ratio_estimate():
    for n in range(3, 11):
        for shape in shapes(n):
            m = shape[0]
            d = n-m
            if d < 2:
                continue
            heights = [sum(a > j for a in shape[1:]) for j in range(m)]
            ratio = prod((m-j)/(m-j+h) for j, h in enumerate(heights))
            exact = len(tableaux(shape))/(comb(n, d)*len(tableaux(shape[1:])))
            assert ratio == pytest.approx(exact)
            assert ratio >= exp(-d*(1+log(n))/m)
            for r in range(d, n):
                if (n-r)**2 >= 2*n*(1+log(n)):
                    assert comb(r, d)/comb(n, d)/ratio <= (r/n)**(d/2)


@pytest.mark.parametrize("t", [0.05, 0.1, 0.25, 0.75, 1.])
def test_product_lower_bound(t):
    for k in [2, 4, 10, 30, 60]:
        lower = exp(-k*t-1.5/t)/sqrt(k+1)
        assert abs(rectangle_coefficient(k, -t)) >= lower
