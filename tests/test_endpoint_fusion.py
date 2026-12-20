"""Independent finite checks for the polar formula and consecutive batches."""
from collections import defaultdict
from functools import lru_cache
from itertools import permutations
from math import factorial, sqrt

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.linalg import expm

from test_hecke_crystal import _rsk, hb, tableaux


def _labels(n):
    return [(p, r) for s in hb.shapes(n) for p in tableaux(s) for r in tableaux(s)]


def _kl_matrix(words):
    """Twist the ordinary KL basis at v=1, using the simple-reflection recursion."""
    index = {g: j for j, g in enumerate(words)}
    length = {g: len(hb._reduced(g)) for g in words}

    @lru_cache(maxsize=None)
    def untwisted(g):
        if length[g] == 0:
            return {(g, 0): 1}
        i = next(i for i in range(len(g)-1) if g[i] > g[i+1])
        old = untwisted(hb.swap(g, i, i+1))
        # Right multiplication by T_i + v^{-1}, then subtract the
        # lower KL terms indexed by right descents at i.
        terms = defaultdict(int)
        for (x, power), coeff in old.items():
            descent = x[i] > x[i+1]
            terms[hb.swap(x, i, i+1), power] += coeff
            terms[x, power + (1 if descent else -1)] += coeff
            if descent and power == -1:
                for term, c in untwisted(x).items():
                    terms[term] -= coeff*c
        return {key: c for key, c in terms.items() if c}

    h = np.zeros((len(words), len(words)))
    for j, g in enumerate(words):
        for (x, power), coeff in untwisted(g).items():
            assert (x == g and power == 0) or (length[x] < length[g] and power < 0)
            h[index[x], j] += (-1)**(length[x]+length[g])*coeff
    return h


def _operator(words, n):
    """Build both regular actions directly in word coordinates."""
    index = {g: j for j, g in enumerate(words)}
    a = np.zeros((len(words), len(words)))
    for col, g in enumerate(words):
        for j in range(n):
            for i in range(j):
                a[index[hb.swap(g, i, j)], col] += n-j
                a[index[hb.swap(g, *sorted((g.index(i), g.index(j))))], col] += n-j
    return a


@pytest.mark.parametrize("n", range(1, 6))
def test_signed_pivots_and_two_filtrations(n):
    words = list(permutations(range(n)))
    labels = _labels(n)
    f = hb.fourier(n, 0.)
    scores = np.array([sum((n-i)*x for t in pair for i, x in enumerate(hb.tableau_contents(t)))
                       for pair in labels])
    np.testing.assert_allclose(f @ _operator(words, n), scores[:, None]*f, atol=1e-12)
    h = _kl_matrix(words)
    np.testing.assert_array_equal(np.diag(h), 1)
    fh = f @ h
    target = np.zeros_like(fh)
    for col, g in enumerate(words):
        p, r = _rsk(g)
        pivot = labels.index((p, r))
        sign = (-1)**sum(x-1 for x in p)
        target[pivot, col] = sign
        assert sign*fh[pivot, col] > 0
        other = (scores >= scores[pivot]) & (np.arange(len(words)) != pivot)
        np.testing.assert_allclose(fh[other, col], 0, atol=1e-12)
        # Preserve structural zeros when testing the scaled QR expression.
        fh[other, col] = 0.
        fh[:, col] *= np.exp(4*np.minimum(0, scores-scores[pivot]))/abs(fh[pivot, col])
    q, r = np.linalg.qr(fh)
    assert np.linalg.norm(q*np.sign(np.diag(r))-target, 2) < .005


@pytest.mark.parametrize("n", [2, 3, 4])
def test_qr_flow_in_word_coordinates(n):
    """Compare the short continuous flow with direct QR before saddle instability."""
    words = list(permutations(range(n)))
    a = _operator(words, n)
    width = (n-1).bit_length()
    bits = np.array([[int(b) for x in g for b in format(x, f"0{width}b")] for g in words])
    mask = np.zeros_like(a)
    equal = np.ones_like(a, dtype=bool)
    for bit in bits.T:
        mask += equal*(bit[:, None] - bit[None, :])
        equal &= bit[:, None] == bit[None, :]

    def rhs(_, state):
        q = state.reshape(a.shape)
        return (q @ (mask*(q.T @ a @ q))).ravel()

    flow = solve_ivp(rhs, (0., .1), np.eye(len(words)).ravel(), t_eval=[.1],
                     method="DOP853", rtol=1e-10, atol=1e-12)
    assert flow.success
    q, r = np.linalg.qr(expm(.1*a))
    np.testing.assert_allclose(flow.y[:, 0].reshape(a.shape), q*np.sign(np.diag(r)), atol=1e-9)


def _draw_count(m, b):
    """First-row hook draws, tracking only the number of distinct labels."""
    total = np.zeros(b+1)
    for shape in hb.shapes(m):
        counts = np.zeros(b+1)
        counts[0] = len(tableaux(shape))**2/factorial(m)
        for j in range(shape[0]):
            h = shape[0]-j+sum(length > j for length in shape[1:])
            new = counts*(b-np.arange(b+1))/(h+b)
            counts -= new
            counts[1:] += new[:-1]
        total += counts
    return total


@pytest.mark.parametrize("n", range(2, 7))
def test_crossing_law_and_star_residual(n):
    words = list(permutations(range(n)))
    index = {g: j for j, g in enumerate(words)}
    labels = _labels(n)
    f = hb.fourier(n, 0.)
    for m in range(1, n):
        b = n-m
        state = np.zeros(len(words))
        expected = 0.
        for shape in hb.shapes(m):
            paths = tableaux(shape)
            expected += len(paths)**2/factorial(m)*(shape[0]-2*sqrt(m))**2
            for p in paths:
                q = p + (1,)*b
                state[labels.index((q, q))] = sqrt(len(paths)/factorial(m))
        psi = f.T @ state
        crossings = [sum(x >= m for x in g[:m]) for g in words]
        measured = np.bincount(crossings, weights=psi**2, minlength=b+1)
        np.testing.assert_allclose(measured, _draw_count(m, b), atol=1e-12)
        assert measured[0] <= .5 + 1e-12
        for x in range(m, n):
            star = sum(psi[[index[hb.swap(g, i, x)] for g in words]] for i in range(m))
            assert np.linalg.norm(star-2*sqrt(m)*psi)**2 == pytest.approx(expected)


@pytest.mark.parametrize("m", [3, 4, 5, 11, 32])
def test_two_instabilities_in_every_bruhat_order(m):
    u = tuple(range(m, 2*m)) + tuple(range(m))
    separate = tuple(reversed(range(m))) + tuple(reversed(range(m, 2*m)))
    single = hb.swap(u, 1, m+1)
    for v in (separate, single):
        for k in range(1, 2*m+1):
            assert all(x <= y for x, y in zip(sorted(v[:k]), sorted(u[:k])))
        p, q = _rsk(v)
        assert p == q
        delta = np.cumsum(hb.tableau_contents(_rsk(u)[0])) - np.cumsum(hb.tableau_contents(p))
        if v == separate:
            assert all(x >= k*(k-1)/8 for k, x in enumerate(delta, 1))
        else:
            assert p == (1, 2)+(1,)*(m-2)+(3, 2, 3)+(2,)*(m-3)
            assert 2*sum(delta) == 4*m*m+2*m-4


def test_qr_rotation_law_on_interleaving_pairs():
    n = 4
    words = list(permutations(range(n)))
    index = {w: j for j, w in enumerate(words)}
    scores = np.array([sum((n-i)*x for p in _rsk(w)
                           for i, x in enumerate(hb.tableau_contents(p)))
                       for w in words])
    pairs = [(index[w], index[hb.swap(w, 0, 2)]) for w in words if w[0] < w[2]]

    def rotations(t):
        q = np.eye(len(words))
        for i, j in pairs:
            a = np.arctan(.01*np.exp(t*(scores[j]-scores[i])))
            q[np.ix_([i, j], [i, j])] = [[np.cos(a), -np.sin(a)],
                                          [np.sin(a), np.cos(a)]]
        return q

    t = .2
    q, r = np.linalg.qr(np.exp(t*scores)[:, None]*rotations(0.))
    np.testing.assert_allclose(q*np.sign(np.diag(r)), rotations(t), atol=1e-12)
