"""Test the open-cycle rotations against subgroup traces in a real Young basis."""
from itertools import permutations
from math import factorial, prod, sqrt

import numpy as np
import pytest

from experiments.strip_lift import representation, tableaux
from experiments.word_mark import (
    corners, edge, gate, interval_chain, marked_transform, rank_sweep, shapes,
)


def cycles(parts):
    perm = []
    for length in parts:
        a = len(perm)+1
        perm.extend(range(a+1, a+length))
        perm.append(a)
    return tuple(perm)


@pytest.mark.parametrize("n", range(1, 9))
def test_pointed_characters(n):
    q = marked_transform(n)
    expected = []
    for size in range(n):
        for mu in shapes(size):
            g = cycles(mu + (n-size,))
            z = prod(j**mu.count(j)*factorial(mu.count(j)) for j in set(mu))
            values = []
            for lam, r in corners(n):
                trace = np.diag(representation(lam, g))
                mask = np.array([w[-1] == r+1 for w in tableaux(lam)])
                values.append(sum(trace[mask])*sqrt(len(trace)/(mask.sum()*n*z)))
            expected.append(values)
    np.testing.assert_allclose(q, expected, atol=1e-13)
    np.testing.assert_allclose(q.T @ q, np.eye(len(q)), atol=1e-13)


def test_all_rotations():
    for s in range(1, 101):
        for right in (False, True):
            g = gate(s, right)
            np.testing.assert_allclose(g.T @ g, np.eye(4), atol=1e-14)
            if s == 1:
                assert not g[:2, ::2].any()


@pytest.mark.parametrize("right", [False, True])
@pytest.mark.parametrize("complement", [False, True])
@pytest.mark.parametrize("end", [1, 7])
def test_sparse_rank_circuit_against_whole_tensor(right, complement, end):
    length = 6
    mats = [edge(s, right, complement) for s in range(end+length-2, end-1, -1)]
    dim = 2**length
    direct = np.eye(dim)
    for pos, gate4 in enumerate(mats):
        direct = np.kron(np.eye(2**pos), np.kron(gate4, np.eye(2**(length-2-pos)))) @ direct
    sparse = np.zeros_like(direct)
    for i in range(dim):
        occupied = tuple(k for k in range(length) if (i >> (length-1-k)) & 1)
        for targets, amp in rank_sweep(mats, occupied).items():
            j = sum(1 << (length-1-k) for k in targets)
            sparse[j, i] = amp
    np.testing.assert_allclose(sparse, direct, atol=2e-13)


@pytest.mark.parametrize("end", [1, 2, 89])
def test_rectangle_masses(end):
    start = end+20
    mats = [edge(s, True, False) for s in range(start, end-1, -1)]
    edges = [m[np.ix_([2, 1], [2, 1])] / m[0, 0] for m in mats]
    for l, r in [(0, 21), (1, 19), (14, 21), (20, 21)]:
        a = interval_chain(edges, l, r)
        np.testing.assert_allclose(a.T @ a, np.eye(len(a)), atol=1e-13)
        for split in range(l+1, r+1):
            block = a[split-l:, :split-l]
            assert np.linalg.matrix_rank(block, tol=1e-13) <= 1
            mass = sum((1 if y < r else start-r)/(start-l) for y in range(split, r+1))
            mass *= 1 + sum((start-l)/((start-x)*(start-x+1))
                            for x in range(l+1, split))
            assert np.isclose(mass, np.sum(block**2), atol=1e-13)


@pytest.mark.parametrize("m", [1, 2, 3])
def test_two_exposed_prefixes_and_common_spectator(m):
    perms = list(permutations(range(1, m+1)))
    for mu in shapes(m):
        vectors = tableaux(mu)
        small = np.array([representation(mu, g) for g in perms])
        small *= sqrt(len(vectors)/factorial(m))
        norm = 0.
        for lam in shapes(2*m):
            paths = tableaux(lam)
            large = np.zeros((len(perms), len(paths), len(paths)))
            for i, g in enumerate(perms):
                for u in perms:
                    # Marks to ordinary by u, ordinary to marks by g u^{-1}.
                    h = tuple(m+k for k in u) + tuple(g[u.index(k)] for k in range(1,m+1))
                    large[i] += representation(lam, h)
            large *= sqrt(len(paths)/(factorial(2*m)*factorial(m)))
            data = np.einsum("gpq,gab->pqab", small, large)
            spectator = {}
            for a, row in enumerate(paths):
                for b, col in enumerate(paths):
                    if row[:m] not in vectors or col[:m] not in vectors:
                        np.testing.assert_allclose(data[:, :, a, b], 0, atol=2e-13)
                        continue
                    p, q = vectors.index(row[:m]), vectors.index(col[:m])
                    z = spectator.setdefault((row[m:], col[m:]), data[p, q, a, b])
                    expected = np.zeros((len(vectors),)*2)
                    expected[p, q] = z
                    np.testing.assert_allclose(data[:, :, a, b], expected, atol=2e-13)
            mass = sum(abs(z)**2 for z in spectator.values())
            # Character inner product for the LR coefficient.
            lr = 0.
            for i, a in enumerate(perms):
                for j, b in enumerate(perms):
                    both = a + tuple(m+k for k in b)
                    lr += np.trace(representation(lam, both))*np.trace(small[i])*np.trace(small[j])
            lr /= factorial(m)*len(vectors)
            assert np.isclose(mass, factorial(m)**2*len(paths)*lr/(factorial(2*m)*len(vectors)**2))
            norm += mass
        assert np.isclose(norm, 1.)


@pytest.mark.parametrize("n", [3, 5, 8])
def test_erasing_content_by_coherent_amplification(n):
    # Include the corner wire before the Hadamards. Verify reflection
    # about the image of the input (the conjugated input reflection).
    from experiments.word_mark import sweep

    labels = corners(n)
    targets = [nu for size in range(n) for nu in shapes(size)]
    d = 1 << (2*n-1).bit_length()
    v = np.zeros((2, d, len(targets), len(labels)))
    target = np.zeros((len(targets), len(labels)))
    for index, (lam, row) in enumerate(labels):
        x = lam[row]-row-1
        for nu, amp in sweep(lam, row).items():
            target[targets.index(nu), index] = amp
            v[0, x % d, targets.index(nu), index] = amp
    steps = int(np.ceil(np.pi/(4*np.arcsin(1/sqrt(d))) - .5))
    atten = sqrt(d)*np.sin(np.pi/(4*steps+2))
    v[1] = sqrt(1-atten**2)*v[0]
    v[0] *= atten
    image = v.reshape(-1, len(labels))
    np.testing.assert_allclose(image.T @ image, np.eye(len(labels)), atol=1e-13)
    state = v.copy()
    for _ in range(steps):
        state[0] -= 2*state[0].mean(axis=0, keepdims=True)
        w = state.reshape(image.shape)
        state = (2*image @ (image.T @ w) - w).reshape(v.shape)
    ideal = np.zeros_like(v)
    ideal[0, :] = target/sqrt(d)
    np.testing.assert_allclose(state, ideal, atol=3e-13)
