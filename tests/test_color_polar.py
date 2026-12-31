"""Grouped-path polar factors and the actual equal-count LR spectrum."""

from itertools import permutations
from math import factorial, prod, sqrt

import numpy as np
import pytest

from experiments.color_kernel import action, dim, identity_section, paths
from experiments.color_polar import (
    channel, charts, grouped, pairs, polar, reversal, singleton_gram, stairs,
)
from experiments.pieri_stream import difference, skew_weight, transpose
from experiments.streaming_induction import partitions
from experiments.young_subgroup_extension import lr_count


def shortest(theta, peak):
    ends = transpose(peak)
    starts = transpose(theta) + (0,)*len(ends)
    heights = [n-starts[i] for i, n in enumerate(ends)]
    return tuple(sum(x >= r for x in heights) for r in range(1, max(heights)+1))


def reference(theta, peak):
    alpha = shortest(theta, peak)
    s = ((),)+tuple(alpha[:i]+(j,) for i, w in enumerate(alpha) for j in range(1, w+1))
    idx = paths((), alpha).index(s)
    weights = []
    for p in paths(theta, peak):
        boxes = [difference(x, y)[0] for x, y in zip(p, p[1:])]
        start, w = 0, 1.
        for size in alpha:
            run = boxes[start:start+size]
            start += size
            if len(set(run)) < size:
                w = 0.
                break
            w *= skew_weight(run, 1)
        weights.append(w)
    assert np.isclose(np.linalg.norm(weights), 1.)
    return sum(np.outer(action(theta, peak, g) @ weights, action((), alpha, g)[:, idx])
               for g in permutations(range(sum(alpha)))) * dim(alpha)/factorial(sum(alpha))


@pytest.mark.parametrize('theta,peak,beta,bands', [
    ((2, 1), (3, 2, 1), (2, 1), [(1,), (2,), (3,)]),
    ((3, 2, 1), (4, 3, 2, 1), (2, 2), [(1,), (2,), (3,), (4,)]),
    ((1,), (3, 2), (3, 1), [(1,), (2,)]),  # overlapping columns
    ((1,), (2, 1, 1), (2, 1), [(1,), (2, 3)]),
])
def test_both_polar_factors(theta, peak, beta, bands):
    """Build the target twirl independently, keeping every color profile."""
    d, m, alpha = dim(beta), sum(beta), shortest(theta, peak)
    seed = grouped(theta, peak, bands)
    h = reference(theta, peak)
    blocks = identity_section(theta, peak)
    labels = list(blocks)
    target = np.vstack([sqrt(factorial(m)/dim(alpha))*h.T @ blocks[z].T for z in labels])
    w = np.kron(np.eye(d), target)
    src = np.kron(np.eye(d), seed)
    dst = w @ src
    b = np.zeros_like(dst)
    p = np.zeros((len(src),)*2)
    for g in permutations(range(m)):
        v = action((), beta, g)
        p += np.kron(v, action(theta, peak, g))/factorial(m)
        idx = [labels.index(tuple(z[i] for i in g)) for z in labels]
        chunk = dst.reshape(d, len(labels), dim(alpha), -1)[:, idx]
        moved = np.einsum('ai,bj,izjc->azbc', v, action((), alpha, g), chunk)
        b += moved.reshape(dst.shape)/factorial(m)
    a = p @ src
    np.testing.assert_allclose(b, w @ a, atol=3e-13)
    np.testing.assert_allclose(polar(b) @ polar(a).T, w @ p, atol=3e-13)
    assert np.linalg.matrix_rank(a, tol=1e-10) == np.linalg.matrix_rank(p, tol=1e-10) > 0
    if len(bands) == m:
        db = grouped(theta, peak, bands[::-1])
        a_rev = p @ np.kron(np.eye(d), action(theta, peak, tuple(reversed(range(m)))) @ db)
        np.testing.assert_allclose(a_rev @ a.T, reversal(m, 1)*p/factorial(m), atol=1e-13)
        if m == 4:
            # Actual two-order stack on the balanced copies, including
            # the coset normalization, compared with the fused formula.
            both = np.hstack([a, a_rev])/sqrt(2)
            scale = prod(channel(1, j-i, (1, 1)) for i, j in pairs(m))
            y = np.linalg.eigvalsh(singleton_gram(m))*scale
            expected = (y+reversal(m, 1)**2/y)/(2*factorial(m))
            actual = np.linalg.svd(both, compute_uv=False)[:d]**2
            np.testing.assert_allclose(sorted(actual), sorted(expected), atol=1e-13)
            # On H the reference is trivial here, with the opposite
            # grouped order because columns were read from the left.
            c_h = sum(action(theta, peak, g) @ db for g in permutations(range(m)))/factorial(m)
            full = np.linalg.svd(np.kron(a, c_h), compute_uv=False)[:d]
            predicted = np.sqrt(np.linalg.eigvalsh(singleton_gram(m)))*scale/factorial(m)
            np.testing.assert_allclose(sorted(full), predicted, atol=1e-13)


@pytest.mark.parametrize('theta,peak', [((1,), (2, 1, 1)), ((2, 1), (3, 2, 1))])
def test_joint_transfer(theta, peak):
    """Twirl BOTH legs before passing to a canonical matched word."""
    m, beta = 3, (2, 1)
    alpha = shortest(theta, peak)
    basis = paths(theta, peak)
    theta_t, peak_t = transpose(theta), transpose(peak)
    v = grouped(theta, peak, [(i+1,) for i in range(len(peak))])
    ht = grouped(theta_t, peak_t, [(i+1,) for i in range(len(peak_t))])
    h = ht[[paths(theta_t, peak_t).index(tuple(map(transpose, p))) for p in basis]]
    group = list(permutations(range(m)))
    section = identity_section(theta, peak)
    rows = [(pi, colors) for pi in group for colors in section]
    table = np.vstack([(section[z] @ action(theta, peak, g)).ravel() for g, z in rows])
    d = dim(beta)*dim(alpha)
    w = np.kron(np.eye(d), table)
    seed = np.kron(np.eye(d), np.kron(v, h))
    raw = (w @ seed).reshape(d, len(rows), -1)
    b = np.zeros_like(w @ seed)
    p = np.zeros((len(seed),)*2)
    index = {row: i for i, row in enumerate(rows)}
    for g in group:
        inv = tuple(g.index(i) for i in range(m))
        for l in group:
            rep = np.kron(action((), beta, g), action((), alpha, l))
            p += np.kron(rep, np.kron(action(theta, peak, g), action(theta, peak, l)))
            dest = [index[tuple(g[pi[l.index(i)]] for i in range(m)),
                          tuple(word[i] for i in inv)] for pi, word in rows]
            b.reshape(raw.shape)[:, dest] += np.einsum('ab,bzc->azc', rep, raw)
    p /= factorial(m)**2
    c = p @ seed
    b /= factorial(m)**2
    np.testing.assert_allclose(b, w @ c, atol=2e-13)
    np.testing.assert_allclose(polar(b) @ polar(c).T, w @ p, atol=3e-13)
    assert np.linalg.norm(w @ p) >= .99


@pytest.mark.parametrize('k,t', [(2, 1), (4, 1), (2, 2)])
def test_reciprocal_charts(k, t):
    a, b = charts(k, t)
    np.testing.assert_allclose(a.T @ b, reversal(k, t)*np.eye(len(a)), atol=3e-13)
    np.testing.assert_allclose(polar(a), polar(b), atol=3e-13)
    if k == 2:
        q = (t,)*t
        spec = [channel(t, 1, tuple(mu)) for mu in partitions(2*t*t)
                for _ in range(lr_count(q, q, tuple(mu))*dim(tuple(mu)))]
        np.testing.assert_allclose(np.linalg.eigvalsh(a.T @ a), sorted(spec), atol=1e-13)


@pytest.mark.parametrize("k", [3, 4])
def test_actual_square_gram(k):
    """No pivot or fused factors are used to build the actual transform."""
    theta, peak = stairs(k-1, 1), stairs(k, 1)
    ref = reference(theta, peak)
    blocks = identity_section(theta, peak)
    # Color zero takes the first component, then alternate the two ends.
    order = list(range(0, k, 2))+list(reversed(range(1, k, 2)))
    a = np.vstack([sqrt(factorial(k))*ref.T @ blocks[tuple(order[i] for i in z)].T
                   for z in permutations(range(k))])
    cards = prod(channel(1, j-i, (1, 1)) for i, j in pairs(k))
    plus, _ = charts(k, 1)
    np.testing.assert_allclose(a @ a.T, plus.T @ plus / cards, atol=5e-13)
    if k % 2 == 0:
        beta = (2,)*(k//2)
        gram = sum(a[0] @ row * action((), beta, z)
                   for z, row in zip(permutations(range(k)), a))
        np.testing.assert_allclose(gram, singleton_gram(k), atol=5e-13)


@pytest.mark.parametrize('k', [4, 6, 8, 10, 12])
def test_balanced_determinant(k):
    g = singleton_gram(k)
    np.testing.assert_allclose(g, g.T, atol=2e-14)
    assert np.linalg.eigvalsh(g)[0] > 0
    # t=1, normalized antisymmetric channel is one. The symmetric channel
    # has log weight log((gap-1)/(gap+1)) and known trace fraction.
    geom = prod(((2*(j-i)-1)/(2*(j-i)+1)) for i, j in pairs(k))**((k+2)/(4*(k-1)))
    assert np.isclose(np.log(np.linalg.eigvalsh(g)).mean(), np.log(geom))
