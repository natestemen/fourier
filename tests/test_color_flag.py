"""Flag shear reconstruction and normalized transfers on actual signed grids."""

from fractions import Fraction
from itertools import combinations, product
from math import comb, prod, sqrt

import numpy as np
import pytest

from experiments.collective_reset import _columns, _inverse
from experiments.color_flag import (
    act, border, dimension, factor, fixed_steps, givens, layer, moving, normalized_steps,
    one_letter_block, root, spin_row, stage, suffix_moment, terminal,
)
from experiments.color_kernel import paths
from experiments.color_polar import polar


def physical(theta, t):
    """Calculate the entire old coefficient by explicit exterior minors."""
    q, a, m = len(theta), theta[0], t*len(theta)
    start = tuple(x for x in theta if x)
    end = tuple(x+t for x in theta)
    basis = paths(start, end)
    blocks = {}
    high_h = tuple(end[:i] for i in range(q+1))
    for j, path in enumerate(basis):
        for mask, v in _inverse(_columns(start, a)+path[1:], high_h):
            b = mask % (1 << (a*q))
            tail = mask >> (a*q)
            idx = 0
            for i in range(m):
                idx = idx*q + ((tail >> (q*i)) % (1 << q)).bit_length()-1
            if b not in blocks:
                blocks[b] = np.zeros((q**m, len(basis)))
            blocks[b][idx, j] = v
    heights = tuple(sum(i < x for x in theta) for i in range(a))
    high = sum(((1 << h)-1) << (q*i) for i, h in enumerate(heights))
    sign = (-1)**sum(h*(h-1)//2 for h in heights)

    def evaluate(g):
        result = np.zeros_like(blocks[high], dtype=complex)
        for mask, block in blocks.items():
            coefficient = 1.
            for i, h in enumerate(heights):
                rows = [j for j in range(q) if mask >> (q*i+j) & 1]
                coefficient *= np.linalg.det(g[rows, :h]).conj()
            result += coefficient*block
        return sign*sqrt(dimension(theta))*result

    return sign*blocks[high], evaluate


@pytest.mark.parametrize('theta,t', [((1, 0), 2), ((1, 0), 3), ((1, 1, 0), 1),
                                    ((2, 1, 0), 1), ((3, 1, 0), 1)])
def test_coherent_old_coefficients(theta, t):
    q = len(theta)
    rng = np.random.default_rng(17)
    projection, evaluate = physical(theta, t)
    for _ in range(4):
        g = np.linalg.qr(rng.normal(size=(q, q))+1j*rng.normal(size=(q, q)))[0]
        np.testing.assert_allclose(terminal(theta, t, projection, g), evaluate(g),
                                   atol=5e-13, rtol=0)


@pytest.mark.parametrize('p,b', [(1, 1), (2, 1), (2, 2), (3, 2), (2, 4)])
def test_block_shear(p, b):
    """Keep both internal groups. The fresh right determinant absorbs its shear."""
    rng = np.random.default_rng(33)
    q = p+b

    def group(n):
        return np.linalg.qr(rng.normal(size=(n, n))+1j*rng.normal(size=(n, n)))[0]

    u, v = group(p), group(b)
    r = np.eye(q)
    for i in range(p):
        for j in range(p, q):
            r = r @ givens(q, i, j, rng.uniform(.35, .95), rng.uniform(0, 6))
    left, right = np.eye(q, dtype=complex), np.eye(q, dtype=complex)
    left[:p, :p], right[p:, p:] = u, v
    g = left @ r @ right
    _, n = factor(g)
    local = np.zeros_like(n)
    local[:p, :p] = factor(u)[1]
    local[p:, p:] = n[p:, p:]
    np.testing.assert_allclose(n, border(u, r) @ local, atol=1.e-12)
    assert np.linalg.norm(n - border(np.eye(p), r) @ local) > .01
    np.testing.assert_allclose(moving(g)[1], moving(r @ right)[1] @ moving(left)[1],
                               atol=2.e-12)


def test_three_band_unitary():
    theta = (2, 1, 0)
    a, evaluate = physical(theta, 1)
    identity = np.eye(a.shape[1])
    gram = np.zeros_like(identity, dtype=complex)
    for first, second, leaves in normalized_steps(theta, a):
        gram += first.conj().T @ first
        np.testing.assert_allclose(sum(b.conj().T @ b for b in second), identity,
                                   atol=2.e-13)
        for b, leaf in zip(second, leaves, strict=True):
            np.testing.assert_allclose(b @ first, leaf, atol=1.e-13)
    np.testing.assert_allclose(gram, identity, atol=2.e-13)

    # At squared cosine 3/4, the first marginal is not even diagonal
    # in the local 12 pair sectors in the canonical polar identification.
    g = givens(3, 0, 1, .75, 0.)
    effect = np.zeros_like(gram)
    for r, w in layer(theta, 2):
        y = evaluate(g @ r)
        effect += w*y.conj().T @ y
    np.testing.assert_allclose(np.linalg.eigvalsh(effect), [71/90, 79/90, 79/90]+[1.5]*3,
                               atol=1.e-13)
    swap = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]])
    u = polar(a)
    pair = u.conj().T @ act(swap, 3, u)
    assert np.linalg.norm(effect @ pair-pair @ effect) > .28


def test_same_second_gate_on_every_branch():
    theta = (2, 1, 0)
    a, evaluate = physical(theta, 1)
    first, second = fixed_steps(theta, a)
    for steps in (first, second):
        gram = sum(b.conj().T @ b for _, b in steps)
        np.testing.assert_allclose(gram, np.eye(len(gram)), atol=2.e-13)
    for (u, v), (_, p) in zip(first, layer(theta, 1), strict=True):
        for (r, z), (_, w) in zip(second, layer(theta, 2), strict=True):
            full = act(u @ r, 3, z @ v)
            np.testing.assert_allclose(full, sqrt(p*w)*evaluate(u @ r), atol=2.e-13)


@pytest.mark.parametrize("theta,t", [((2, 1, 0), 1), ((4, 2, 0), 2), ((1, 0), 2)])
def test_last_metric(theta, t):
    """Compare the beta moments with the actual last rotation integral."""
    q = len(theta)
    n = q*t
    if q == 2:  # singular channel removed by the actual old projection
        cols = np.linalg.qr(physical(theta, t)[0])[0]
    else:
        # Test a small subspace with exactly t fresh letters.
        words = [i for i in range(q**n) if np.base_repr(i, q).count(str(q-1)) == t]
        cols = np.zeros((q**n, 3))
        cols[words] = np.linalg.qr(np.random.default_rng(4).normal(size=(len(words), 3)))[0]
    size = cols.shape[1]
    actual = np.zeros((size, size), dtype=complex)
    expected = np.zeros_like(actual)
    shifts = [q-1-i+v-theta[-1] for i, v in enumerate(theta[:-1])]
    for g, weight in layer(theta, q-1, order=t+1, phases=2*t+1):
        d, b = moving(g)
        y = np.prod(d**theta)*act(b, n, cols)
        actual += weight*dimension(theta)/dimension(theta[:-1])*(y.conj().T @ y)

    def raise_one(x, i):
        op = np.zeros((q, q))
        op[i, -1] = 1.
        x = x.reshape((q,)*n + (-1,))
        return sum(np.moveaxis(np.tensordot(op, x, axes=(1, j)), 0, j)
                   for j in range(n)).reshape(cols.shape)

    def visit(i, left, z, w):
        if i < 0:
            expected[:] += w*(z.T @ z)
            return
        for r in range(left+1):
            if r:
                z = raise_one(z, i)/r
            s = t-left+r
            if shifts[i] <= s:
                assert np.linalg.norm(z) < 1.e-12
                continue
            a = shifts[i]-s
            visit(i-1, left-r, z, w*shifts[i]/(a*comb(a+r, r)))

    visit(q-2, t, cols, 1.)
    np.testing.assert_allclose(actual, expected, atol=1.e-12, rtol=0)
    assert np.linalg.eigvalsh(actual).min() >= 1-1.e-12


@pytest.mark.parametrize("heights,t,gaps", [
    ((1, 1, 1, 1), 2, (1, 1, 1)),
    ((2, 1, 2, 1), 2, (3, 1, 2)),
    ((1, 3, 1), 3, (2, 1)),
])
def test_four_band_product_and_same_top_frame(heights, t, gaps):
    q = sum(heights)
    theta = np.repeat([sum(gaps[i:]) for i in range(len(heights))], heights)
    g = np.eye(q)
    composed = np.eye(q)
    coeff = 1.
    rng = np.random.default_rng(170)
    start = 0
    for h in heights:
        end = start+h
        r = np.eye(q)
        for i, j in combinations(range(end), 2):
            if j >= start:
                r = r @ givens(q, i, j, rng.uniform(.4, .95), rng.uniform(0, 6))
        d, b = moving(r)
        composed = b @ composed
        coeff *= np.prod(d**theta)
        g = g @ r
        start = end
    d, b = moving(g)
    assert t > min(gaps)
    np.testing.assert_allclose(b, composed, atol=2.e-12)
    np.testing.assert_allclose(np.prod(d**theta), coeff, atol=1.e-13)


@pytest.mark.parametrize('d', [1, 2, 3, 5, 12, 25])
def test_rank_two_row(d):
    for u in range(d+1):
        amplitudes = spin_row(d, u)
        assert abs(amplitudes @ amplitudes-1) < 1.e-13
        # Highest weight under total raising fixes consecutive amplitudes.
        for r in range(u):
            assert abs(sqrt((d-r)*(r+1))*amplitudes[r+1] +
                       sqrt((u-r)*(u+r+1))*amplitudes[r]) < 1.e-13
        assert abs(amplitudes[0]**2-prod((d+1-i)/(d+1+i) for i in range(1, u+1))) < 1e-13


@pytest.mark.parametrize("theta", [(3, 3, 3, 0), (7, 7, 5, 2, 2, 1), (6, 3, 2, 0)])
def test_suffix_moment(theta):
    for counts in product(range(4), repeat=len(theta)-1):
        expected = Fraction(1)
        for i, r in enumerate(counts):
            a = len(counts)-i+theta[i]-theta[-1]
            b = a-sum(counts[i:])
            if b <= 0:
                expected = None
                break
            expected *= Fraction(a, b*comb(b+r, r))
        assert suffix_moment(theta, counts) == expected


def test_same_band_distinct_moments():
    assert suffix_moment((3, 3, 3, 0), (1, 0, 0)) == Fraction(1, 5)
    assert suffix_moment((3, 3, 3, 0), (0, 0, 1)) == Fraction(1, 2)


@pytest.mark.parametrize("theta", [(1, 0), (2, 1, 0), (5, 3, 1, 0)])
def test_mark_erasure_polar(theta):
    q = len(theta)
    words, rows, block, scale = one_letter_block(theta)
    allowed = np.array([all(a <= b for a, b in enumerate(sorted(w))) for w in words])
    gram = block.T @ block
    spectrum = np.linalg.eigvalsh(gram)
    assert spectrum[0] >= scale**-2-1.e-12 and spectrum[-1] <= 1+1.e-12
    np.testing.assert_allclose(gram[allowed][:, ~allowed], 0.)
    prepared = block @ root(gram, True)
    np.testing.assert_allclose(prepared.T @ prepared, np.eye(len(words)), atol=1.e-13)

    # Decode the count coordinates at a complex angle and compare with the
    # angular formula, normalized independently by exact Haar quadrature.
    if q > 3:
        return
    def index(word):
        return np.ravel_multi_index(word, (q,)*q)

    incoming = np.eye(q**q)[:, [index(w) for w in words]]
    expected_gram = np.zeros_like(gram, dtype=complex)
    for g, w in layer(theta, q-1):
        y = stage(theta, q-1, g) @ incoming
        expected_gram += w*y.conj().T @ y
    np.testing.assert_allclose(gram*scale**2, expected_gram, atol=1.e-12)
    g = np.eye(q)
    for i in range(q-1):
        g = g @ givens(q, i, q-1, .27+.2*i, 1.7+i)
    d, n = factor(g)
    decoded = np.zeros_like(incoming, dtype=complex)
    for (label, word), row in zip(rows, prepared, strict=True):
        angular = 1.
        if label:
            moment = suffix_moment(theta, [int(j == label) for j in range(1, q)])
            angular = -n[label-1, -1]/sqrt(moment)
        decoded[index(word)] += angular*row
    decoded *= sqrt(dimension(theta)/dimension(theta[:-1]))*np.prod(d**theta)
    actual = act(g.conj().T, q, decoded)
    expected = stage(theta, q-1, g) @ incoming @ root(expected_gram, True)
    np.testing.assert_allclose(actual, expected, atol=1.e-12)
