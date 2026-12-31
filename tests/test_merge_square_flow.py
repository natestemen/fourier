"""Checks of the rectangular isometry and its local generators on small S_k."""
from functools import lru_cache
from itertools import permutations
from math import factorial, sqrt

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from experiments import merge_limit as ml
from experiments import square_recoupling as sr


@lru_cache(None)
def _cycles(k, mask):
    """Coefficients of C_S(q), by enumerating subgroup permutations."""
    subset = [i for i in range(k) if mask >> i & 1]
    group = tuple(permutations(range(k)))
    index = {g: j for j, g in enumerate(group)}
    out = np.zeros((len(subset)+1, len(group), len(group)))
    for targets in permutations(subset):
        sigma = dict(zip(subset, targets, strict=True))
        seen = set()
        cycles = 0
        for a in subset:
            if a not in seen:
                cycles += 1
                while a not in seen:
                    seen.add(a)
                    a = sigma[a]
        for j, g in enumerate(group):
            h = tuple(g[sigma.get(i, i)] for i in range(k))
            out[cycles, index[h], j] += 1
    return out


def _center(k, mask, q):
    return np.polynomial.polynomial.polyval(q, _cycles(k, mask))


def _root(matrix):
    w, u = np.linalg.eigh(matrix)
    assert w.min() > 0
    return (u*np.sqrt(w)) @ u.T


def _stack(k, m, p):
    full = (1 << k)-1
    f = np.linalg.solve(_center(k, full, p+m), _center(k, full, p))
    g = [(-1)**a.bit_count()*np.linalg.solve(_center(k, a, p), _center(k, a, -m))
         for a in range(full+1)]
    return f, g, np.vstack([_root(v @ f) for v in g])


@lru_cache(None)
def _swap(k, i, j):
    group = tuple(permutations(range(k)))
    index = {g: n for n, g in enumerate(group)}
    out = np.zeros((len(group), len(group)))
    for n, g in enumerate(group):
        h = list(g)
        h[i], h[j] = h[j], h[i]
        out[index[tuple(h)], n] = 1
    return out


def _generator(k, m, p):
    """Subset inversion of the full star resolvents in the variable p."""
    eye = np.eye(factorial(k))
    masks = range(1 << k)
    delta = []
    for a in masks:
        value = np.zeros_like(eye)
        for i in range(k):
            if a >> i & 1:
                star = sum((_swap(k, i, j) for j in range(i) if a >> j & 1),
                           np.zeros_like(eye))
                value += np.linalg.inv(p*eye+star) - np.linalg.inv((p+m)*eye+star)
        delta.append(value)
    _, g, w = _stack(k, m, p)
    up = np.zeros((len(w), len(w)))
    blocks = up.reshape(len(masks), len(eye), len(masks), len(eye))
    for a in masks:
        for b in masks:
            if a != b and a & b == a:
                r = sum((-1)**(b ^ u).bit_count()*delta[u] for u in masks
                        if a & u == a and u & b == u)
                blocks[b, :, a, :] = -.5*_root(np.linalg.solve(g[b], g[a])) @ r
    return up - up.T


@pytest.mark.parametrize("k,m,p", [(1, 1, 1), (2, 2, 3.25), (3, 5, 3), (4, 4, 4)])
def test_cycle_normalization_and_derivative(k, m, p):
    f, g, w = _stack(k, m, p)
    eye = np.eye(factorial(k))
    np.testing.assert_allclose(sum(g) @ f, eye, atol=2e-13)
    np.testing.assert_allclose(w.T @ w, eye, atol=2e-13)
    a = _generator(k, m, p)
    eps = 1e-5
    derivative = (_stack(k, m, p+eps)[2]-_stack(k, m, p-eps)[2])/(2*eps)
    np.testing.assert_allclose(a @ w, derivative, atol=5e-10, rtol=1e-8)


@pytest.mark.parametrize("k,m,p", [(2, 2, 2), (3, 4, 3)])
def test_selecting_all_edges_recovers_rectangle_exchange(k, m, p):
    _, _, w = _stack(k, m, p)
    group = tuple(permutations(range(k)))
    fourier = np.vstack([
        sqrt(sr.dim(lam)/len(group))*np.stack([sr.action((), lam, g).ravel()
                                              for g in group], axis=1)
        for lam in sr.shapes(k)
    ])
    direct, _ = ml.projected_extreme(p, m, k)
    np.testing.assert_allclose(fourier @ w[-len(group):], direct, atol=1e-13)


def test_every_mask_size_matches_tableau_prefix_probabilities():
    k, m, p = 4, 7, 5
    group = tuple(permutations(range(k)))
    blocks = _stack(k, m, p)[2].reshape(1 << k, len(group), -1)
    for lam in sr.shapes(k):
        vectors = sqrt(sr.dim(lam)/len(group))*np.array([
            sr.action((), lam, g).ravel() for g in group
        ])
        law = ml.shape_weights(p, m, lam)/ml.total_norm2(p, m, lam)
        for h in range(k+1):
            gram = sum(b.T @ b for a, b in enumerate(blocks) if a.bit_count() == h)
            np.testing.assert_allclose(gram @ vectors, law[h]*vectors, atol=3e-14)


@lru_cache(None)
def _word_sums(k, q):
    """Sum ordered transposition words by support, including repeated draws."""
    eye = np.eye(factorial(k))
    layers = [{} for _ in range(q+1)]
    for i in range(k):
        words = {1 << i: eye}
        for level in layers:
            nxt = {}
            for support, total in words.items():
                level[support] = level.get(support, 0) + total
                for j in range(i):
                    h = support | (1 << j)
                    nxt[h] = nxt.get(h, 0) + total @ _swap(k, i, j)
            words = nxt
    return layers


def _binomial(a, exponent, q):
    value = term = np.eye(len(a))
    for j in range(q):
        term = ((exponent-j)/(j+1))*(a @ term)
        value = value + term
    return value


def _local(k, m, s, q):
    """Finite word and binomial construction in increasing s, regular at zero."""
    n = factorial(k)
    up = np.zeros((n << k, n << k))
    blocks = up.reshape(1 << k, n, 1 << k, n)
    for a in range(1 << k):
        for ell, level in enumerate(_word_sums(k, q)):
            scale = sum((1+s*s)**(-j) for j in range(1, ell+2))
            for h, word in level.items():
                d = (h & ~a).bit_count()
                if d:
                    # Sum k^(ell+1) possible draws instead of taking their average.
                    coeff = (-1/m)**ell*s**(2*ell+1-d)*scale
                    blocks[a | h, :, a, :] += coeff*word
        for b in range(1 << k):
            if a == b or a & b != a:
                continue
            earlier = a
            for i in range(k):
                if (b ^ a) >> i & 1:
                    star = sum((_swap(k, i, j) for j in range(k) if earlier >> j & 1),
                               np.zeros((n, n)))
                    factor = (_binomial(star*(s*s/m), .5, q)
                              @ _binomial(-star/m, -.5, q))
                    blocks[b, :, a, :] = factor @ blocks[b, :, a, :]
                    earlier |= 1 << i
    return up-up.T


@pytest.mark.parametrize("m,s", [(24, .4), (24, 1.), (48, sqrt(2))])
def test_local_terms_match_subset_inversion(m, s):
    p = m/(s*s)
    exact = (-2*m/s**3)*_generator(3, m, p)
    np.testing.assert_allclose(_local(3, m, s, 13), exact, atol=1e-12, rtol=1e-11)


@pytest.mark.parametrize("p,m", [(16, 16), (16, 32), (32, 16)])
def test_ordered_evolution_from_empty_mask(p, m):
    k = 2
    initial = np.eye(8, 2)

    def rhs(s, w):
        return (_local(k, m, s, 10) @ w.reshape(initial.shape)).ravel()

    sol = solve_ivp(rhs, (0., sqrt(m/p)), initial.ravel(), method="DOP853",
                    rtol=2e-11, atol=2e-13)
    assert sol.success
    np.testing.assert_allclose(sol.y[:, -1].reshape(initial.shape), _stack(k, m, p)[2],
                               atol=1e-11, rtol=1e-11)


def test_square_inclusion_bound_after_arbitrary_other_bits():
    k = 4
    m = 8*k
    _, _, w = _stack(k, m, m)
    blocks = w.reshape(1 << k, factorial(k), -1)
    gram = [b.T @ b for b in blocks]
    for a, omitted in enumerate(gram):
        for i in range(k):
            if not a >> i & 1:
                included = gram[a | (1 << i)]
                assert np.linalg.eigvalsh(9*omitted-7*included).min() > -1e-13
