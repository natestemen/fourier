"""The three-letter witness and both shell restrictions on a local term."""

from itertools import combinations, permutations
from math import exp, sqrt

import numpy as np
import pytest

from experiments.hecke_barrier import fourier, swap


def inv(g):
    return sum(x > y for i, x in enumerate(g) for y in g[i+1:])


def witness(n, t):
    group = list(permutations(range(n)))
    counts = np.array(list(map(inv, group)))
    local = np.array([inv(g[:3]) for g in group])
    v = np.exp(t*counts)
    v /= np.linalg.norm(v)
    w = v*(-1)**local*np.exp(-2*t*local)
    w /= np.linalg.norm(w)
    assert abs(w @ v) < 1e-12
    return group, v, w


@pytest.mark.parametrize("n", [3, 4, 5])
@pytest.mark.parametrize("t", [-0.65, -0.03, 0., 0.27, 0.7])
def test_two_sided_derivative(n, t):
    group, v, w = witness(n, t)
    f0 = fourier(n, 0.)
    transport = f0.T @ fourier(n, t)
    step = 1e-6
    velocity = f0.T @ (fourier(n, t+step)-fourier(n, t-step))/(2*step)
    u = np.ones(len(group))/sqrt(len(group))
    np.testing.assert_allclose(transport @ v, u, atol=1e-10)
    sign = transport @ w
    for i in range(2):
        exchanged = [group.index(swap(g, i, i+1)) for g in group]
        np.testing.assert_allclose(sign[exchanged], -sign, atol=1e-10)

    def z3(x):
        return sum(exp(2*x*inv(g)) for g in permutations(range(3)))

    expected = 1/sqrt(z3(t)*z3(-t))
    assert expected > 1/128
    assert w @ (transport.T @ velocity) @ v == pytest.approx(expected, abs=2e-8)
    assert sign @ (velocity @ transport.T) @ u == pytest.approx(expected, abs=2e-8)


def local_term(group, sites, rng):
    """Arbitrary matrix for each set of values, independent of the other wires."""
    terms = {}
    out = np.zeros((len(group), len(group)), complex)
    for col, g in enumerate(group):
        data = tuple(g[i] for i in sites)
        fiber = tuple(sorted(data))
        orders = list(permutations(fiber))
        if fiber not in terms:
            shape = (len(orders), len(orders))
            a = rng.normal(size=shape)+1j*rng.normal(size=shape)
            terms[fiber] = a/np.linalg.norm(a, 2)
        for order, y in enumerate(orders):
            dest = list(g)
            for i, x in zip(sites, y):
                dest[i] = x
            out[group.index(tuple(dest)), col] = terms[fiber][order, orders.index(data)]
    return out


@pytest.mark.parametrize("t", [-1., -0.03, 0., 0.04, 0.8])
def test_one_prefix_position_and_shell_support(t):
    n = 5
    rng = np.random.default_rng(51)
    group, v, w = witness(n, t)
    g = np.array(group)
    ranks = n-g if t >= 0 else g+1
    maximum = ranks[:, :3].max(axis=1)
    for i in range(3):
        a, b = sorted(set(range(3))-{i})
        exchanged = np.array([group.index(swap(word, a, b)) for word in group])
        plus = g[:, a] < g[:, b]
        delta = np.array([inv(swap(word, a, b))-inv(word) for word in group])
        m = np.exp(t*delta)
        for j in range(3):
            for rest in combinations(range(3, n), j):
                h = local_term(group, (i,)+rest, rng)
                np.testing.assert_allclose(h, h[np.ix_(exchanged, exchanged)])
                reduced = (h-h*m[None, :]/m[:, None])*plus[:, None]*plus[None, :]
                np.testing.assert_allclose(w @ h @ v, w @ reduced @ v, atol=1e-12)
                assert np.max(abs(reduced[g[:, None, i] == g[None, :, i]])) < 1e-12
                shells = [4, 8]
                for k in shells:
                    ket = v*((maximum > k/2) & (maximum <= k))
                    for l in shells:
                        bra = w*((maximum > l/2) & (maximum <= l))
                        ket_hit = ket*np.any(ranks[:, rest] <= l, axis=1)
                        bra_hit = bra*np.any(ranks[:, rest] <= k, axis=1)
                        value = bra @ h @ ket
                        np.testing.assert_allclose(value, bra_hit @ reduced @ ket_hit,
                                                   atol=1e-12)
                        assert abs(value) <= (100*abs(t)*np.linalg.norm(ket_hit)
                                              *np.linalg.norm(bra_hit)+1e-12)
