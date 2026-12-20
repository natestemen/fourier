"""Local QR flow expansion in the word basis and its first-column obstruction."""
from collections import defaultdict
from itertools import combinations, permutations
from math import comb, factorial, log

import numpy as np
import pytest
from scipy.linalg import expm

from test_endpoint_fusion import _operator, hb


def _j(x):
    return np.tril(x, -1)-np.triu(x, 1)


def _support_expansion(n, a, words, order):
    pos = {w: i for i, w in enumerate(words)}
    size = len(words)
    pieces = [None, {}]
    for i, j in combinations(range(n), 2):
        block = np.zeros((size, size))
        for col, w in enumerate(words):
            block[pos[hb.swap(w, i, j)], col] = a*(2*n-j-max(w[i], w[j]))
        pieces[1][frozenset((i, j))] = (block, 2*n*abs(a))
    for k in range(2, order+1):
        mats = defaultdict(lambda: np.zeros((size, size)))
        weights = defaultdict(float)
        for p in range(1, k):
            for s, (x, cx) in pieces[p].items():
                for t, (y, cy) in pieces[k-p].items():
                    z = _j(y)
                    bracket = x @ z-z @ x
                    if not s & t:
                        np.testing.assert_allclose(bracket, 0., atol=1e-15)
                        continue
                    mats[s | t] += bracket/(k-1)
                    weights[s | t] += 2*cx*cy/(k-1)
        pieces.append({s: (m, weights[s]) for s, m in mats.items()})
    return pieces


def _budgets(n, a, order):
    b = defaultdict(float)
    b[1, 2] = abs(a)*2*n
    for k in range(2, order+1):
        for r in range(2, min(n, k+1)+1):
            for p in range(1, k):
                for i in range(2, r+1):
                    for j in range(max(r-i+1, 2), r+1):
                        b[k, r] += (2*comb(r, i)*comb(i, i+j-r)*b[p, i]
                                    *b[k-p, j]/(k-1))
    return b


@pytest.mark.parametrize("n", [2, 3, 4])
@pytest.mark.parametrize("sgn", [-1, 1])
def test_support_selector_against_positive_qr(n, sgn):
    a = sgn/(96*n*n)
    order = 8
    words = list(permutations(range(n)))
    op = _operator(words, n)
    pieces = _support_expansion(n, a, words, order)
    b = _budgets(n, a, order)
    k_total = np.zeros_like(op)
    for k, per_set in enumerate(pieces[1:], 1):
        for s, (mat, weight) in per_set.items():
            assert len(s) <= k+1
            assert weight == pytest.approx(b[k, len(s)], rel=1e-13, abs=1e-30)
            np.testing.assert_allclose(mat, mat.T, atol=1e-15)
            assert np.linalg.norm(_j(mat), 1) <= weight+1e-15
        k_total += sum(mat for mat, _ in per_set.values())
        if k == 1:
            np.testing.assert_allclose(k_total, a*op, atol=1e-15)
    q, r = np.linalg.qr(expm(a*op))
    q *= np.sign(np.diag(r))
    np.testing.assert_allclose(k_total, a*(q.T @ op @ q), atol=1e-14, rtol=0.)


@pytest.mark.parametrize("n", [3, 9, 64, 1024])
def test_uniform_envelope(n):
    order = 18
    g = 1/96
    b = _budgets(n, g/n**2, order)
    for k in range(1, order+1):
        d = (k+1)/n*sum(comb(n, r)*b[k, r] for r in range(2, min(n, k+1)+1))
        assert d <= 2*g*(48*g)**(k-1)
    for r in range(2, min(n, order+1)+1):
        assert comb(n-1, r-1)*sum(b[k, r] for k in range(1, order+1)) <= 4*g


@pytest.mark.parametrize("n", range(2, 6))
def test_first_qr_column(n):
    size = factorial(n)
    op = _operator(list(permutations(range(n))), n)
    top = 2*comb(n+1, 3)
    assert 2*op[:, 0] @ op[:, 0] == 8*sum((j-1)*(n+1-j)**2 for j in range(2, n+1))
    for t in (1/(96*n*n), log(3*(n-1))/(4*n), log(size)/top):
        y = expm(t*op)[:, 0]
        prob = y.sum()**2/(size*(y @ y))
        assert prob == pytest.approx(np.exp(2*t*top)/(size*(y @ y)))
        assert prob <= 1/(1+(n-1)*np.exp(-4*n*t))+1e-12
    assert log(y @ y) >= log(size)-1e-12


def _profile_operator(words, left, right):
    """Weighted A with separate costs for the two indices."""
    n = len(left)-1
    pos = {w: i for i, w in enumerate(words)}
    result = np.zeros((len(words), len(words)))
    for col, w in enumerate(words):
        for i, j in combinations(range(n), 2):
            result[pos[hb.swap(w, i, j)], col] += (
                left[max(w[i], w[j])+1:].sum()+right[j+1:].sum())
    return result


@pytest.mark.parametrize("n", range(3, 6))
def test_separate_prefix_witnesses_with_unequal_weights(n):
    from test_hecke_crystal import _inverse_scan, _rsk

    words = list(permutations(range(n)))
    rng = np.random.default_rng(51+n)
    left, right = rng.uniform(.01, .14, size=(2, n+1))
    op = _profile_operator(words, left, right)
    exponential = expm(op)
    f = hb.fourier(n, 0.)
    labels = [(p, q) for a in hb.shapes(n) for p in hb.tableaux(a) for q in hb.tableaux(a)]
    wmat = f[[labels.index(_rsk(w)) for w in words]].T
    q, _ = np.linalg.qr(exponential)
    hook = {j: (1,)*(j-1)+(2,)+(1,)*(n-j) for j in range(2, n+1)}
    for r in range(2, n):
        d = factorial(n-r+1)
        assert all(w[:r-1] == tuple(range(r-1)) for w in words[:d])
        # Use direct inputs and their exact QR flag, with no KL rescaling.
        for side in (0, 1):
            weights = (left, right)[side]
            vector = np.zeros(len(words))
            for j in range(r, n+1):
                label = (hook[j], hook[n])[::1-2*side]
                assert (words.index(_inverse_scan(*label)) < d) == (j > r)
                vector[labels.index(label)] = (r-1)/np.sqrt(j*(j-1))
            vector[labels.index(((1,)*n, (1,)*n))] = -(r-1)/np.sqrt(n)
            witness = np.linalg.solve(exponential, f.T @ vector)
            witness /= np.linalg.norm(witness)
            np.testing.assert_allclose(q[:, :d].T @ witness, 0., atol=2e-13)
            assert np.linalg.norm(wmat[:, :d].T @ witness) >= .5*np.exp(-r*weights[r])-1e-13


@pytest.mark.parametrize("n", [3, 4, 5])
def test_left_obstruction_survives_complex_recording_gauge(n):
    from test_hecke_crystal import _rsk

    words = list(permutations(range(n)))
    rng = np.random.default_rng(61+n)
    left, right = rng.uniform(.01, .12, size=(2, n+1))
    exponential = expm(_profile_operator(words, left, right))
    f = hb.fourier(n, 0.)
    labels = [(p, q) for a in hb.shapes(n) for p in hb.tableaux(a) for q in hb.tableaux(a)]
    gauge = np.eye(len(words), dtype=complex)
    size = (n-1, n-1)
    m, _ = np.linalg.qr(rng.normal(size=size)+1j*rng.normal(size=size))
    hook = [(1,)*(j-1)+(2,)+(1,)*(n-j) for j in range(2, n+1)]
    for p in hook:
        rows = [labels.index((p, q)) for q in hook]
        gauge[np.ix_(rows, rows)] = m
    q, _ = np.linalg.qr(exponential)
    cols = [labels.index(_rsk(w)) for w in words]
    ideal = f.T @ gauge[:, cols]
    right_scores = np.array([sum(right[k]*sum(hb.tableau_contents(p)[:k])
                                 for k in range(2, n+1)) for p in hook])
    second = np.exp(right_scores)*m[:, -1]
    for r in range(2, n):
        x = np.array([(r-1)/np.sqrt(j*(j-1)) if j >= r else 0. for j in range(2, n+1)])
        vector = np.zeros(len(words), dtype=complex)
        vector[labels.index(((1,)*n, (1,)*n))] = -np.sqrt(n-1)*(x @ second)
        for j, p in enumerate(hook):
            vector[[labels.index((p, t)) for t in hook]] = x[j]*second
        witness = np.linalg.solve(exponential, f.T @ vector)
        witness /= np.linalg.norm(witness)
        d = factorial(n-r+1)
        np.testing.assert_allclose(q[:, :d].T @ witness, 0., atol=2e-13)
        assert np.linalg.norm(ideal[:, :d].conj().T @ witness) >= .5*np.exp(-r*left[r])-1e-13
