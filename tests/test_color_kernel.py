"""Two independent descents, normalized kernel reduction and signed gauge."""

from collections import defaultdict
from itertools import permutations, product
from math import comb, factorial, prod, sqrt

import numpy as np
import pytest

from experiments.color_kernel import (
    action, canonical, dim, identity_section, kernel, paths, priority, unpack,
)
from experiments.colored_jm import descent
from experiments.double_pieri import cell
from experiments.fused_paths import _rectangle
from experiments.joint_seed import _reversed
from experiments.pieri_stream import difference, skew_weight, transpose
from experiments.streaming_induction import partitions
from experiments.strip_lift import extensions


@pytest.mark.parametrize("theta,m", [
    ((), 3), ((1,), 3), ((2, 2), 2), ((2, 1), 3), ((3, 2, 1), 3),
])
def test_both_actions_from_one_section(theta, m):
    basis, rows, matrix = descent(theta, m)
    for peak in sorted({p[m] for p in basis}):
        idx = [basis.index(h+v[-2::-1]) for v in paths(theta, peak) for h in paths(theta, peak)]
        np.testing.assert_allclose(unpack(theta, peak, rows), matrix[:, idx],
                                   atol=2e-13, rtol=0)


def signed(chain, runs, sign):
    weight, start = 1., 0
    cut = [chain[0]]
    for r in runs:
        strip = tuple(difference(chain[i], chain[i+1])[0] for i in range(start, start+r))
        if len(set(strip)) != r:
            return None, 0.
        weight *= skew_weight(strip, sign)
        start += r
        cut.append(chain[start])
    return tuple(cut), weight


def shortest(theta, peak):
    cols = transpose(peak)
    old = transpose(theta)+(0,)*(len(cols)-len(transpose(theta)))
    height = max(x-y for x, y in zip(cols, old, strict=True))
    runs = tuple(sum(x-y >= i for x, y in zip(cols, old, strict=True))
                 for i in range(1, height+1))
    return runs


def row_index(shape):
    line = ((),)+tuple(shape[:i]+(j,) for i, width in enumerate(shape)
                       for j in range(1, width+1))
    return paths((), shape).index(line)


def paired_copies(blocks, beta, alpha, word):
    """Check (5a) without choosing bases on the two LR multiplicities.

    Extract just the H leg for the product of equal-color permutation
    groups. Each slice indexed by the H carrier must be a V copy of
    the same tuple. The reshaping is a tensor product of Fourier blocks.
    """
    groups = [tuple(i for i, v in enumerate(word) if v == c) for c in dict.fromkeys(word)]
    restored = np.zeros_like(blocks)
    norm2 = 0.
    for nu in product(*(map(tuple, partitions(len(g))) for g in groups)):
        size = prod(map(dim, nu))
        projected = np.zeros((len(blocks), size, size, dim(beta), dim(alpha)))
        reps = []
        for parts in product(*(permutations(range(len(g))) for g in groups)):
            perm = tuple(i for g, p in zip(groups, parts) for i in (g[j] for j in p))
            irrep = np.ones((1, 1))
            for shape, p in zip(nu, parts):
                irrep = np.kron(irrep, action((), shape, p))
            v, h = action((), beta, perm), action((), alpha, perm)
            reps.append((irrep, v))
            projected += np.einsum("ij,cvh->cijvh", irrep, blocks @ h.T)
        projected *= sqrt(size)/len(reps)
        norm2 += np.linalg.norm(projected)**2
        # Inverse extraction of the H copy supplied the V index.
        restored += np.einsum("ciivh->cvh", projected)*sqrt(size)
        for irrep, v in reps:
            moved = np.einsum("ab,cijbh->cijah", v, projected)
            wanted = np.einsum("bj,cibah->cijah", irrep, projected)
            np.testing.assert_allclose(moved, wanted, atol=2e-13, rtol=0)
    np.testing.assert_allclose(restored, blocks, atol=2e-13, rtol=0)
    np.testing.assert_allclose(norm2, np.linalg.norm(blocks)**2, atol=2e-13)


@pytest.mark.parametrize("theta,peak,beta", [
    ((2, 1), (3, 2, 1), (2, 1)),
    ((2, 1), (3, 2, 1, 1), (2, 1, 1)),
])
def test_histogram_isometry_on_multiplicities(theta, peak, beta):
    """Verify the multinomial and both irrep dimensions in (5)."""
    m, k = sum(beta), 1+len(set(theta))
    group = list(permutations(range(m)))
    alpha = shortest(theta, peak)
    skew = paths(theta, peak)
    w = np.array([signed(p, alpha, 1)[1] for p in skew])

    def extend(shape, vec):
        s = row_index(shape)
        return sum(np.outer(action(theta, peak, g) @ vec, action((), shape, g)[:, s])
                   for g in group) * dim(shape)/factorial(m)

    j = extend(alpha, w)
    proj = sum(action(theta, peak, g)*action((), beta, g)[row_index(beta), row_index(beta)]
               for g in group) * dim(beta)/factorial(m)
    eig, vec = np.linalg.eigh(proj)
    copies = [extend(beta, v) for v in vec[:, eig > .5].T]
    assert len(copies) == 2
    histograms = {tuple(word.count(c) for c in range(k))
                  for word in product(range(k), repeat=m)}
    gram = np.zeros((len(copies),)*2)
    for hist in histograms:
        size = factorial(m)//prod(map(factorial, hist))
        u = kernel(theta, peak, hist)
        assert tuple(canonical(hist).count(c) for c in range(k)) == hist
        np.testing.assert_allclose(u.T, u, atol=1e-13, rtol=0)
        block = np.stack([(i.T @ u @ j).ravel() for i in copies])
        paired_copies(block.reshape(len(copies), dim(beta), dim(alpha)),
                      beta, alpha, canonical(hist))
        gram += size*factorial(m)/(dim(alpha)*dim(beta)) * (block @ block.T)
    np.testing.assert_allclose(gram, np.eye(len(copies)), atol=2e-13, rtol=0)


@pytest.mark.parametrize("theta,m", [((2, 1), 3), ((2, 2), 3), ((1,), 3), ((), 3)])
def test_one_sided_isometry(theta, m):
    """Recover every column on the shortest H line from a normalized kernel."""
    basis, rows, matrix = descent(theta, m)
    for peak in sorted({p for p, _ in extensions(theta, m)}):
        alpha = shortest(theta, peak)
        skew = paths(theta, peak)
        w = np.array([signed(p, alpha, 1)[1] for p in skew])
        assert np.isclose(w @ w, 1.)
        # Build J with J|row reading> = w, via Young matrix units.
        s = row_index(alpha)
        j = sum(np.outer(action(theta, peak, g) @ w, action((), alpha, g)[:, s])
                for g in permutations(range(m))) * dim(alpha)/factorial(m)
        np.testing.assert_allclose(j[:, s], w, atol=1e-13)
        np.testing.assert_allclose(j.T @ j, np.eye(dim(alpha)), atol=1e-13)
        matrices = identity_section(theta, peak)
        packed = {c: sqrt(factorial(m)/dim(alpha))*j.T @ a.T for c, a in matrices.items()}
        np.testing.assert_allclose(sum(u.T @ u for u in packed.values()), np.eye(len(skew)),
                                   atol=2e-13, rtol=0)
        target = []
        for v in skew:
            indices = [basis.index(h+v[-2::-1]) for h in skew]
            target.append(matrix[:, indices] @ w)
        restored = []
        for row in rows:
            dest, colors = zip(*row, strict=True)
            restored.append(sqrt(dim(alpha)/factorial(m))*action((), alpha, dest)[s]
                            @ packed[colors])
        np.testing.assert_allclose(restored, np.array(target).T, atol=2e-13, rtol=0)


def signed_descent(v, h):
    """Sequence of masks restored to the original order on both axes."""
    p, r = len(v)-1, len(h)-1
    theta = v[0]
    result = defaultdict(float)
    for a, c, bits, amp in _rectangle(v, h):
        if not theta:
            result[bits,] += amp
            continue
        child = signed_descent(_reversed(a, theta[0], len(theta)),
                               _reversed(c, theta[0], len(theta)))
        for tail, factor in child.items():
            reflected = tuple(int(f"{mask:0{p*r}b}"[::-1], 2) for mask in tail)
            result[(bits,)+reflected] += amp*factor
    return result


def placement(row, v, h, k):
    vi = [i for i, count in enumerate(v) for _ in range(count)]
    hj = [j for j, count in enumerate(h) for _ in range(count)]
    masks = [0]*k
    keys = []
    for i, (j, c) in enumerate(row):
        bit = 1 << (vi[i]*len(h)+hj[j])
        if masks[c] & bit:
            return (), 0.
        masks[c] |= bit
        keys.append((vi[i], priority(c), hj[j]))
    inv = sum(a > b for i, a in enumerate(keys) for b in keys[i+1:])
    return tuple(masks), (-1)**inv/sqrt(prod(map(factorial, v+h)))


@pytest.mark.parametrize("theta", [(1,), (2, 1), (3, 2, 1)])
def test_signed_orbit(theta):
    m = 3
    basis, rows, matrix = descent(theta, m)
    for v, h in product(map(tuple, partitions(m)), repeat=2):
        if len(v) == len(h) == m:
            continue
        direct = defaultdict(lambda: np.zeros(len(rows)))
        for index, p in enumerate(basis):
            a, x = signed(p[m:][::-1], v, -1)
            c, y = signed(p[:m+1], h, 1)
            if abs(x*y) > 1e-14:
                direct[a, c] += x*y*matrix[:, index]
        orbit = [placement(row, v, h, 1+len(set(theta))) for row in rows]
        for (a, c), actual in direct.items():
            masks = signed_descent(a, c)
            expected = [amp*masks[key] for key, amp in orbit]
            np.testing.assert_allclose(actual, expected, atol=2e-13, rtol=0)


@pytest.mark.parametrize("k,t", [(3, 1), (4, 2), (3, 3), (2, 4)])
def test_full_reference(k, t):
    phase = 1.
    for r in range(k):
        width = r*t
        low = tuple(a*t for a in reversed(range(r)) for _ in range(t))

        def shape(i, j):
            return (width+i,)*j+tuple(x+i for x in low if x+i)

        for i, j in product(range(1, t+1), repeat=2):
            step = cell(shape(i-1, j-1), shape(i, j-1), shape(i-1, j), 1, -1, 1)
            expected = (-1)**(width+j-1)
            np.testing.assert_allclose(dict(step)[shape(i, j)], expected, atol=2e-13)
            phase *= expected
    assert phase == (-1)**(t*comb(k*t, 2))
