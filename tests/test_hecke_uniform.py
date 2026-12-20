"""Checks of the time-dependent Hecke generator and its support estimates."""

from functools import cache
from itertools import combinations, permutations
from math import comb, factorial

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from experiments import hecke_barrier as hb


def close(a, b, tol=1e-12):
    np.testing.assert_allclose(a, b, atol=tol, rtol=0)


def comm(a, b):
    return a @ b-b @ a


def insert(c, support, n):
    """Operator on relative ranks at one prescribed set of positions."""
    words = tuple(permutations(range(n)))
    index = {g: j for j, g in enumerate(words)}
    small = tuple(permutations(range(len(support))))
    out = np.zeros((len(words), len(words)))
    for col, word in enumerate(words):
        values = sorted(word[i] for i in support)
        ranks = tuple(values.index(word[i]) for i in support)
        v = list(word)
        for local, value in zip(small, c[:, small.index(ranks)], strict=True):
            for i, rank in zip(support, local, strict=True):
                v[i] = values[rank]
            out[index[tuple(v)], col] = value
    return out


def reorder(pi):
    """Column indexed by the input word. Position i goes to pi[i]."""
    words = tuple(permutations(range(len(pi))))
    index = {g: j for j, g in enumerate(words)}
    inverse = np.argsort(pi)
    return np.eye(len(words))[:, [index[tuple(g[j] for j in inverse)] for g in words]]


@pytest.mark.parametrize("n,r,support", [
    (4, 2, (1, 3)), (5, 3, (0, 2, 3)), (5, 4, (0, 3, 4)),
])
def test_reindex_by_pattern_rank(n, r, support):
    rng = np.random.default_rng(n+r)
    c = rng.normal(size=(factorial(r), factorial(r)))
    for inside in permutations(support):
        pi = tuple(dict(zip(support, inside, strict=True)).get(i, i) for i in range(n))
        action = reorder(pi)
        original = np.zeros_like(action)
        rewritten = np.zeros_like(action)
        for a in combinations(range(n), r):
            if len(set(a) | set(support)) < n:
                continue
            j = len(set(a) & set(support))
            moved = [i for i in range(n) if pi[i] in a]
            p = tuple(a.index(pi[i]) for i in moved)
            assert sum(x > y for i, x in enumerate(p) for y in p[i+1:]) <= j*r
            local = reorder(p)
            original += comm(insert(c, a, n), action)
            rewritten += insert(c-local @ c @ local.T, a, n) @ action
        close(original, rewritten)


@pytest.mark.parametrize("n", [3, 9, 25, 67])
def test_exact_overlap_weights(n):
    for r in range(2, n+1):
        for s in range(2, n+1):
            count, weighted = 0, 0
            for j in range(min(r, s)+1):
                v = r+s-j
                if v > n:
                    continue
                ways = comb(n-2, v-2)*comb(v-2, s-2)*comb(s, j)
                count += ways
                weighted += ways*j
            assert count == comb(n-2, s-2)*comb(n, r)
            assert weighted*n == count*r*s


def data(n, left, i):
    s, ascent = hb.regular(n, i, 0., left)
    words = tuple(permutations(range(n)))
    index = {g: j for j, g in enumerate(words)}
    d = np.zeros_like(s)
    for col, g in enumerate(words):
        for end, sign in ((i, -1), (i+1, 1)):
            for start in range(end):
                a, b = sorted((g.index(start), g.index(end))) if left else (start, end)
                d[index[hb.swap(g, a, b)], col] += sign
    # Expansion of the two scalar functions in the JM formula.
    b2 = (d-s)/3
    b4 = 2*s/15 - s @ d @ d/30 - 7*d/90 - d @ d @ d/45
    zero = np.zeros_like(s)
    return {(left, i): ([s, zero, b2, zero, b4], [s, ascent])}


def recover(n, marks, inputs):
    """Two successive ordinary group averages on the small coefficient."""
    result = np.zeros_like(next(iter(marks.values())))
    for left in (True, False):
        total = np.zeros_like(result)
        for word in permutations(range(n)):
            prefix = np.eye(len(total))
            for i in hb._reduced(word):
                s = inputs[left, i][0][0]
                total += prefix @ marks[left, i] @ s @ prefix.T
                prefix = prefix @ s
            total += prefix @ result @ prefix.T
        result = total/factorial(n)
    return result


@cache
def coefficients(n):
    inputs = {}
    for left in (False, True):
        for i in range(n-1):
            inputs.update(data(n, left, i))
    # Coefficients of sech(t), -tanh(t).
    rho = [(1., 0.), (0., -1.), (-.5, 0.), (0., 1/3), (5/24, 0.)]
    g = [None]
    m = {key: [marks] for key, (_, marks) in inputs.items()}
    for k in range(1, 5):
        rhs = {}
        for key, (b, _) in inputs.items():
            rhs[key] = k*b[k] - sum(a*rho[a][p]*m[key][k-a][p]
                                    for a in range(1, k+1) for p in range(2))
            for a in range(2, k):
                rhs[key] -= comm(g[k-a], b[a])
        g.append(recover(n, rhs, inputs))
        close(g[k], -g[k].T)
        for key, (b, _) in inputs.items():
            close(comm(g[k], b[0]), rhs[key])
            m[key].append([sum(comm(g[l], m[key][k-l][p]) for l in range(1, k+1))/k
                           for p in range(2)])
    return g[1:]


@pytest.mark.parametrize("n", [2, 3, 4])
def test_small_generator_and_directed_time_propagation(n):
    generators = coefficients(n)
    close(generators[0], hb.tangent(n))
    f = hb.fourier(n, 0.)
    for t in (-.01, .005):
        def rhs(u, state):
            a = sum(u**j*b for j, b in enumerate(generators))
            return (a @ state.reshape(len(a), len(a))).ravel()

        y0 = np.eye(len(f)).ravel()
        sol = solve_ivp(rhs, [0., t], y0, rtol=1e-12, atol=1e-14)
        assert sol.success
        v = sol.y[:, -1].reshape(f.shape)
        close(v.T @ v, np.eye(len(v)))
        direct = f.T @ hb.fourier(n, t)
        assert np.linalg.norm(v-direct, 2) < n*abs(n*t)**5


def test_no_four_site_terms_at_second_order():
    c2 = coefficients(2)[1]
    c3 = coefficients(3)[1]-sum(insert(c2, s, 3) for s in combinations(range(3), 2))
    predicted = sum(insert(c2, s, 4) for s in combinations(range(4), 2))
    predicted += sum(insert(c3, s, 4) for s in combinations(range(4), 3))
    close(predicted, coefficients(4)[1])
