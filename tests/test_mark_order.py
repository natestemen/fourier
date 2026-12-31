"""Independent small Young-matrix checks for docs/qft/routing/mark-order.md."""

from itertools import permutations
from math import comb, factorial, sqrt

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from experiments.mark_order import (
    adjacent_pairs, compose, exact_weight, hook_mass, inverse, join_paths,
    marked_input, prefix_weight,
)
from experiments.streaming_induction import tableau_contents, tableaux, young_generator
from experiments.strip_lift import digits, representation


def test_isolated_direct_links():
    rng = np.random.default_rng(67)
    for m in (1, 3, 10):
        t = 16*m
        g = tuple(rng.permutation(m)+1)
        u = tuple(rng.permutation(t)+1)
        v = tuple(rng.permutation(t)+1)
        p = marked_input(g, u, v)
        assert sorted(p) == list(range(1, 2*t+m+1))
        for x in range(1, len(p)+1):
            y = p[x-1]
            if x <= t:
                assert y > t
            elif x > 2*t-m and (x-2*t+m) % 2:
                k = (x-2*t+m-1)//2
                assert y == 2*t-m+2*g[k] and p[y-1] <= t
            else:
                assert y <= t
        # Conjugating ordinary labels only changes the averaged bijections.
        h = tuple(rng.permutation(t)+1)
        r = h + tuple(range(t+1, len(p)+1))
        assert compose(compose(r, p), inverse(r)) == marked_input(
            g, compose(h, u), compose(v, inverse(h))
        )


@pytest.mark.parametrize("t,mu", [(2, (2,)), (2, (1, 1)), (3, (2, 1)), (3, (3,))])
def test_projected_fourier_amplitudes(t, mu):
    # Tiny t to permit direct sums. All crossed cells in these examples
    # are incomparable, though the asymptotic mass bound needs larger t.
    m = sum(mu)
    sigma = (t, t)
    lam = sigma + mu
    paths = tableaux(lam)
    fixed = (1,)*t + (2,)*t
    low = tableaux(mu)
    rows = [paths.index(join_paths(fixed, w)) for w in low]
    cols = np.eye(len(paths))[:, rows]
    ops = {i: csr_matrix(young_generator(lam, i)) for i in range(1, 2*t+m)}
    half = list(permutations(range(1, t+1)))
    prefix_matrix = sum(representation(sigma, tuple(t+x for x in v) + u)
                        for u in half for v in half)
    z = prefix_matrix[tableaux(sigma).index(fixed), tableaux(sigma).index(fixed)]
    z *= sqrt(len(prefix_matrix) / factorial(2*t)) / factorial(t)
    assert abs(z) > 1e-5
    h = hook_mass(sigma, mu)
    assert np.isclose(h, len(paths)/(comb(2*t+m, m)*len(prefix_matrix)*len(low)))
    a = tableau_contents(fixed)[-m:]
    factors = np.array([exact_weight(a, tuple(y-2 for y in tableau_contents(w)))
                        for w in low])
    for g in permutations(range(1, m+1)):
        actual = np.zeros((len(low), len(low)))
        for u in half:
            for v in half:
                perm = compose(marked_input(g, u, v), adjacent_pairs(t, m))
                y = cols
                for level, i in enumerate(digits(perm), 1):
                    for j in reversed(range(i, level)):
                        y = ops[j] @ y
                actual += y[rows]
        actual *= sqrt(len(paths) / factorial(2*t+m)) / factorial(t)
        expected = sqrt(h)*z * sqrt(len(low)/factorial(m)) * representation(mu, g)
        expected *= np.outer(factors, factors)
        np.testing.assert_allclose(actual, expected, atol=1e-13)


@pytest.mark.parametrize("m", [1, 2, 5, 10, 30, 80])
def test_prefix_products_and_flattening(m):
    t = 16*m
    rng = np.random.default_rng(378)
    p = 1 - comb(2*t, t//2-1)/comb(2*t, t)
    assert p >= 0.5
    for j in (t//2, t-1, t):
        sigma = (2*t-j, j)
        a = tuple(int(z) for z in rng.integers(7*m-1, 2*t, size=m))
        for mu in ((m,), (1,)*m, (m//2+1,) + (1,)*(m-m//2-1)):
            b = tuple(int(z) for z in rng.integers(-m-1, m-2, size=m))
            exact = exact_weight(a, b)
            np.testing.assert_allclose(prefix_weight(a, b, 48), exact, atol=1e-13, rtol=0)
            w = sqrt(hook_mass(sigma, mu)) * exact**2
            assert w > sqrt(.5)
            attenuation = 1 / (2*w*sqrt(p))
            assert 0 <= attenuation <= 1
            assert np.isclose(np.sin(3*np.arcsin(attenuation*w*sqrt(p))), 1)
