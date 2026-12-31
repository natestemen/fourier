"""Check the singlet encoder using small permutation and color matrices."""

from itertools import permutations, product
from math import factorial

import numpy as np
import pytest

from experiments.frame_resource import fourier_blocks


def positive_power(matrix, power):
    values, vectors = np.linalg.eigh(matrix)
    assert values.min() > -1e-10
    values[values < 1e-12] = 0
    if power < 0:
        assert values.min() > 0
    return (vectors * values**power) @ vectors.T


def gram(n, rank):
    """Entry from the number of cycles of the relative permutation."""
    group = list(permutations(range(n)))
    quotients = np.argsort(group, axis=1)[:, np.array(group)]
    answer = np.empty((len(group), len(group)))
    for i, j in np.ndindex(answer.shape):
        q = quotients[i, j]
        seen = set()
        cycles = 0
        for a in range(n):
            if a not in seen:
                cycles += 1
                while a not in seen:
                    seen.add(a)
                    a = q[a]
        answer[i, j] = rank**(cycles-n)
    return answer


def test_vectorized_matrix_units_and_distinct_color_seed():
    n, d = 3, 4
    group = list(permutations(range(n)))
    words = np.array(list(product(range(d), repeat=n)))
    distinct = np.array([len(set(w)) == n for w in words])
    rows = np.arange(len(words))
    v = np.zeros((len(words), len(words), len(group)))
    for i, g in enumerate(group):
        dest = np.ravel_multi_index(words[:, np.argsort(g)].T, (d,)*n)
        v[dest, rows, i] = d**(-n/2)
    a = (v*distinct[None, :, None]).reshape(-1, len(group))
    v = v.reshape(-1, len(group))
    g = gram(n, d)
    np.testing.assert_allclose(v.T @ v, g, atol=1e-13)
    e = v @ positive_power(g, -0.5)
    np.testing.assert_allclose(e.T @ e, np.eye(len(group)), atol=1e-13)
    np.testing.assert_allclose(v.T @ a, distinct.mean()*np.eye(len(group)), atol=1e-13)
    projected = e @ (e.T @ a)
    np.testing.assert_allclose(projected @ positive_power(projected.T @ projected, -0.5),
                               e, atol=1e-13)
    for shape, b in fourier_blocks(n).items():
        dim = len(b)
        ratio = np.prod([1+(j-i)/d for i, width in enumerate(shape) for j in range(width)])
        multiplicity = dim * d**n * ratio / factorial(n)
        # Unnormalised matrix units from the group algebra.
        units = (d**(n/2) * np.sqrt(dim/factorial(n)) * (b @ v.T))
        np.testing.assert_allclose(units/np.sqrt(multiplicity), b @ e.T, atol=1e-13)
        units = units.reshape(dim, dim, d**n, d**n)
        for i, j, k, l in product(range(dim), repeat=4):
            np.testing.assert_allclose(units[i, j] @ units[k, l],
                                       units[i, l] * (j == k), atol=1e-13)


@pytest.mark.parametrize("t,s,r,lo,hi", [
    (3, 2, 2, 0.866025, 0.987048), (4, 2, 3, 0.921555, 0.987793),
    (4, 3, 3, 0.958478, 0.987848), (5, 2, 4, 0.943214, 0.988231),
])
def test_coarse_color_average(t, s, r, lo, hi):
    group = list(permutations(range(t)))
    inv = np.argsort(group, axis=1)
    base = gram(t, r)
    full = gram(t, s*r)
    avg, roots = np.zeros_like(full), np.zeros_like(full)
    for a in product(range(s), repeat=t):
        words = np.array(a)[inv]
        same = (words[:, None, :] == words[None, :, :]).all(axis=2)
        local = base*same
        avg += local / s**t
        roots += positive_power(local, 0.5) / s**t
    np.testing.assert_allclose(avg, full, atol=1e-13)
    overlap = positive_power(full, -0.5) @ roots
    np.testing.assert_allclose(overlap, overlap.T, atol=1e-12)
    np.testing.assert_allclose(np.linalg.eigvalsh(overlap)[[0, -1]], [lo, hi],
                               atol=5.1e-7, rtol=0)


@pytest.mark.parametrize("n,b,d", [(4, 2, 4), (4, 3, 8), (5, 2, 16)])
def test_one_placement_and_full_bell_concatenation(n, b, d):
    group = list(permutations(range(n)))
    number = {g: i for i, g in enumerate(group)}
    cols = []
    for tail in permutations(range(n), n-b):
        head = sorted(set(range(n))-set(tail))
        cols.extend(number[p+tail] for p in permutations(head))
    assert len(set(cols)) == factorial(n)
    root = positive_power(gram(n, d), 0.5)
    inv = positive_power(gram(b, d), -0.5)
    ideal = np.eye(len(group))[:, cols]
    combined = root[:, cols] @ np.kron(np.eye(len(group)//len(inv)), inv)
    one = combined[:, :len(inv)]
    np.testing.assert_allclose(one.T @ one, np.eye(len(inv)), atol=1e-12)
    assert np.linalg.norm(one-ideal[:, :len(inv)], 2)**2 <= sum(range(b, n))/d**2
    expected = np.prod([np.sqrt((d+j)/(d-j)) for j in range(b, n)])
    assert np.linalg.cond(combined) == pytest.approx(expected)
    u, _, vh = np.linalg.svd(combined)
    np.testing.assert_allclose(u @ vh, ideal, atol=1e-12)


def wedge_frame(h, q):
    """Return sparse columns. Each interior wedge has increasing order."""
    from collections import defaultdict
    columns = []
    for g in permutations(range(h)):
        col = defaultdict(float)
        for word in permutations(range(q*q), h):
            x = tuple(v//q for v in word)
            y = tuple(v % q for v in word)
            outer = tuple(x[i] for i in np.argsort(g)), y
            parity = sum(a > b for i, a in enumerate(word) for b in word[i+1:])
            col[outer, tuple(sorted(word))] += (-1)**parity / q**h
        columns.append(col)
    return columns


def dot(a, b):
    return sum(x*b.get(k, 0) for k, x in a.items())


@pytest.mark.parametrize("k,h,q", [(2, 0, 2), (3, 0, 3), (3, 1, 3), (3, 2, 3)])
def test_square_wedge_frame(k, h, q):
    from collections import defaultdict
    from experiments.frame_resource import group_tables

    columns = wedge_frame(k, q)
    gram_frame = np.array([[dot(a, b) for b in columns] for a in columns])
    kernel = gram(k, q)
    group = list(permutations(range(k)))
    signs = np.array([(-1)**sum(a > b for i, a in enumerate(g) for b in g[i+1:])
                      for g in group])
    np.testing.assert_allclose(gram_frame, kernel @ (signs[:, None]*kernel*signs),
                               atol=1e-12)
    mul, _ = group_tables(k)
    identity = np.eye(len(group))
    transfer = identity.copy()
    for i in range(k):
        jucys = np.zeros_like(identity)
        for j in range(i):
            trans = tuple(i+j-x if x in (i, j) else x for x in range(k))
            jucys += identity[:, mul[:, group.index(trans)]]
        factor = identity-(jucys @ jucys)/q**2
        transfer = transfer @ factor
    np.testing.assert_allclose(gram_frame, transfer, atol=1e-12)

    # Batched appending with no intermediate normalization.
    old = wedge_frame(h, q)
    extended = []
    for g, col in zip(permutations(range(h)), old, strict=True):
        new = defaultdict(float)
        for ((x, y), occupied), amp in col.items():
            for tail in permutations(sorted(set(range(q*q))-set(occupied)), k-h):
                word = occupied+tail
                parity = sum(a > b for i, a in enumerate(word) for b in word[i+1:])
                outer = x+tuple(t//q for t in tail), y+tuple(t % q for t in tail)
                new[outer, tuple(sorted(word))] += amp*(-1)**parity / q**(k-h)
        direct = columns[group.index(g+tuple(range(h, k)))]
        assert new == pytest.approx(dict(direct))
        extended.append(new)
    old_gram = np.array([[dot(a, b) for b in old] for a in old])
    scale = np.prod([1-i/q**2 for i in range(h, k)])
    np.testing.assert_allclose([[dot(a, b) for b in extended] for a in extended],
                               scale*old_gram, atol=1e-12)


@pytest.mark.parametrize("k,h,q", [(3, 0, 3), (3, 1, 3), (3, 2, 3), (4, 2, 4)])
def test_entire_fresh_run_against_normalized_stars(k, h, q):
    from collections import defaultdict
    from functools import lru_cache

    from experiments.origins_square import batch, recover, step

    @lru_cache(None)
    def frame(r):
        cols = wedge_frame(r, q)
        overlap = np.array([[dot(a, b) for b in cols] for a in cols])
        return cols, positive_power(overlap, -0.5)

    def to_wedge(branches):
        out = defaultdict(float)
        for blue, amplitudes in branches.items():
            columns, polar = frame(k-len(blue))
            for a, col in zip(polar @ amplitudes, columns, strict=True):
                for record, coeff in col.items():
                    out[record, blue] += a*coeff
        return out

    # A nontrivial coherent old input where possible.
    state = np.arange(1., factorial(h)+1)
    state[::2] *= -1
    state /= np.linalg.norm(state)
    columns, polar = frame(h)
    old = defaultdict(float)
    for a, col in zip(polar @ state, columns, strict=True):
        for record, coeff in col.items():
            old[record] += a*coeff
    actual = defaultdict(float)
    for record, coeff in old.items():
        for samples in product(range(q*q), repeat=k-h):
            target, sign = batch(record, samples, q)
            assert recover(target, h, k, q) == (record, samples)
            actual[target] += sign*coeff/q**(k-h)

    sequential = {(record, ()): coeff for record, coeff in old.items()}
    for _ in range(h, k):
        updated = defaultdict(float)
        for record, a in sequential.items():
            for target, sign in step(record, q):
                updated[target] += sign*a/q
        sequential = updated
    assert actual == pytest.approx(dict(sequential), abs=1e-12)

    # Independent operator calculation using right transpositions on the red
    # permutation. Ejecting target u renames it to the last target rank.
    branches = {(): state}
    for i in range(h, k):
        after = {}
        for blue, amplitudes in branches.items():
            r = i-len(blue)
            old_group = list(permutations(range(r)))
            group = list(permutations(range(r+1)))
            embed = np.array([group.index(g+(r,)) for g in old_group])
            jucys = np.zeros((len(group), len(group)))
            for j, g in enumerate(group):
                for a in range(r):
                    swap = list(g)
                    swap[r], swap[a] = swap[a], swap[r]
                    jucys[group.index(tuple(swap)), j] += 1
            root = positive_power(np.eye(len(group))-(jucys @ jucys)/q**2, 0.5)
            after[blue] = root[:, embed] @ amplitudes
            active = sorted(set(range(i))-{a for _, a in blue})
            exchanged = jucys[:, embed] @ amplitudes / q
            for u, label in enumerate(active):
                # Compact the remaining targets in increasing order.
                names = [a for a in range(r+1) if a != u]
                locations = [group.index(tuple(names[x] for x in g)+(u,)) for g in old_group]
                after[blue+((i, label),)] = exchanged[locations]
        branches = after
    expected = to_wedge(branches)
    assert sum(x*x for x in actual.values()) == pytest.approx(1)
    assert max(abs(actual[key]-expected[key]) for key in actual.keys() | expected.keys()) < 1e-12


@pytest.mark.parametrize("k", [2, 3, 4, 5])
def test_unknown_partners_partition_sum(k):
    """Contract the raw Gram on equal blue lists in the full partition sum."""
    from collections import defaultdict

    def partitions_of_slots(n):
        if not n:
            yield ()
            return
        for blocks in partitions_of_slots(n-1):
            yield blocks+((n-1,),)
            for j, block in enumerate(blocks):
                yield blocks[:j]+(block+(n-1,),)+blocks[j+1:]

    q = k
    kernels, groups = {}, {}
    for r in range(1, k+1):
        perms = list(permutations(range(r)))
        groups[r] = {g: i for i, g in enumerate(perms)}
        signs = np.array([(-1)**sum(x > y for i, x in enumerate(g) for y in g[i+1:])
                          for g in perms])
        g = gram(r, q)
        kernels[r] = g @ (signs[:, None]*g*signs)
    by_blue = defaultdict(list)
    for pi, col in groups[k].items():
        for blocks in partitions_of_slots(k):
            blue = tuple(sorted((b, pi[a]) for block in blocks
                                for a, b in zip(block, block[1:])))
            targets = [pi[block[-1]] for block in blocks]
            sigma = tuple(np.argsort(np.argsort(targets)))
            by_blue[blue].append((col, groups[len(blocks)][sigma]))
    overlap = np.zeros_like(kernels[k])
    for blue, terms in by_blue.items():
        cols, rows = np.array(terms).T
        assert len(set(cols)) == len(cols)
        kernel = kernels[k-len(blue)]
        overlap[np.ix_(cols, cols)] += kernel[np.ix_(rows, rows)]/q**(2*len(blue))
    np.testing.assert_allclose(overlap, np.eye(factorial(k)), atol=1e-12)
    if k == 3:
        eig = np.linalg.eigvalsh(kernels[3])
        np.testing.assert_allclose(eig, [(1-1/q**2)*(1-4/q**2)]*2+[(1-1/q**2)**2]*4)
