"""Levi projection, induced charts and a noncommuting product at overlapping tiles."""

from collections import defaultdict
from functools import lru_cache
from itertools import groupby, product
from math import prod, sqrt

import numpy as np
import pytest

from experiments.color_kernel import action, dim, paths
from experiments.double_pieri import cell
from experiments.streaming_induction import added_row


def _words(counts):
    if not any(counts):
        yield ()
    for i, count in enumerate(counts):
        if count:
            for suffix in _words(counts[:i]+(count-1,)+counts[i+1:]):
                yield (i,)+suffix


@lru_cache(maxsize=32)
def _physical(start, rank, t):
    """Evaluate <old highest|T by direct singleton insertions, no Levi formula."""
    peak = tuple(x+t for x in start+(0,)*(rank-len(start)))
    prefix = tuple(start[:i] for i in range(rank+1))
    highest = tuple(peak[:i] for i in range(rank+1))
    basis = paths(start, peak)
    words = list(_words((t,)*rank))
    matrix = np.zeros((len(words), len(basis)))
    for i, letters in enumerate(words):
        state = {(prefix, (start,)): 1.}
        for letter in letters:
            new = defaultdict(float)
            for (old, path), coefficient in state.items():
                partial = {((),): coefficient}
                for j in range(rank):
                    updated = {}
                    for p, value in partial.items():
                        for y, factor in cell(old[j], p[-1], old[j+1],
                                              int(letter == j), -1, 1):
                            if factor:
                                updated[p+(y,)] = value*factor
                    partial = updated
                for p, value in partial.items():
                    new[p, path+(p[-1],)] += value
            state = new
        for (p, path), coefficient in state.items():
            if p == highest:
                matrix[i, basis.index(path)] += coefficient
    return words, matrix


def _chart(start, rank, t):
    padded = start+(0,)*(rank-len(start))
    peak = tuple(x+t for x in padded)
    values, heights = zip(*[(v, len(tuple(group))) for v, group in groupby(padded)])
    slots = tuple(i for i, h in enumerate(heights) for _ in range(h))
    offsets = [sum(heights[:i]) for i in range(len(heights))]
    basis = paths(start, peak)
    rows = [tuple(added_row(x, y)-1 for x, y in zip(p, p[1:])) for p in basis]
    seeds = []
    for ps in product(*(paths((), (t,)*h) for h in heights)):
        row = tuple(offset+added_row(x, y)-1
                    for offset, p in zip(offsets, ps) for x, y in zip(p, p[1:]))
        seeds.append(rows.index(row))
    words, src = _physical(start, rank, t)
    by_allocation = defaultdict(list)
    for i, w in enumerate(words):
        by_allocation[tuple(slots[x] for x in w)].append(i)
    local = [_physical((), h, t) for h in heights]
    physical, induced = [], []
    legal = []
    for key, indices in by_allocation.items():
        order = tuple(i for band in range(len(heights)) for i, x in enumerate(key) if x == band)
        induced.append(action(start, peak, order)[:, seeds])
        inversions = sum(a > b for j, b in enumerate(key) for a in key[:j])
        for index, seed in enumerate(seeds):
            row = tuple(rows[seed][order.index(i)] for i in range(len(order)))
            if row in rows:
                column = (len(induced)-1)*len(seeds)+index
                legal.append((inversions, rows.index(row), column))
        part = np.zeros((len(words), len(seeds)))
        for i in indices:
            embedding = np.ones(1)
            for band, (subwords, block) in enumerate(local):
                subword = tuple(x-offsets[band] for x in words[i] if slots[x] == band)
                embedding = np.kron(embedding, block[subwords.index(subword)])
            part[i] = embedding
        physical.append(part)
    return values, heights, slots, words, src, np.hstack(physical), np.hstack(induced), legal


def _pair(i, j, t, chart):
    """Read pair type by its slot-transposition class sum on physical words."""
    values, heights, slots, words, _, embed, _, _ = chart
    a, b = heights[i], heights[j]
    d = values[i]-values[j]+sum(heights[i+1:j])
    assert min(a, b) == 1  # This sample has no content degeneracies between channels.
    class_sum = np.zeros((len(words), len(words)))
    for n, w in enumerate(words):
        active = [x for x, v in enumerate(w) if slots[v] in (i, j)]
        for r, x in enumerate(active):
            for y in active[:r]:
                z = list(w)
                z[x], z[y] = z[y], z[x]
                class_sum[words.index(tuple(z)), n] += 1
    casimir = embed.T @ class_sum @ embed
    spectrum, basis = np.linalg.eigh(casimir)
    weights = np.full(len(basis), np.nan)
    for u in range(t+1):
        mu = (t+u,)+(t,)*(a+b-2)+(t-u,)
        content = sum(c-r for r, width in enumerate(mu) for c in range(width))
        value = prod((d+1-c)/(d+a+b-1+c) for c in range(1, u+1))
        weights[np.isclose(spectrum, content)] = value
    assert np.isfinite(weights).all()
    stacked = prod((d+a+b+c-r)/(d+a+c-r) for r in range(a) for c in range(t))
    return (basis*weights) @ basis.T, stacked


@pytest.mark.parametrize("theta,rank,t", [
    ((1,), 2, 3),           # Two zero channels.
    ((1, 1), 3, 2),         # Unequal heights, earlier band taller.
    ((1,), 3, 2),           # Unequal heights, later band taller.
    ((2, 1), 3, 2),         # Adjacent overlaps and a noncommuting third pair.
    ((3, 1), 3, 2),         # One overlap, one disjoint neighbor.
    ((4, 2), 3, 2),         # Disjoint.
    ((4, 3, 1), 4, 1),      # Four factors.
])
def test_projected_seed_and_pair_product(theta, rank, t):
    chart = _chart(theta, rank, t)
    values, _, _, _, src, embed, induced, legal = chart
    k = len(values)
    eye = np.eye(embed.shape[1])
    np.testing.assert_allclose(embed.T @ embed, eye, atol=2e-13)
    factors = {(i, j): _pair(i, j, t, chart) for i in range(k) for j in range(i+1, k)}
    scale = 1/sqrt(prod(z for _, z in factors.values()))
    np.testing.assert_allclose(src, scale*embed @ induced.T, atol=3e-13, rtol=0)
    assert np.linalg.matrix_rank(src, tol=1.e-10) == src.shape[1]
    _, rows, cols = zip(*sorted(legal))
    assert sorted(rows) == list(range(len(induced)))
    triangular = induced[np.ix_(rows, cols)]
    np.testing.assert_allclose(np.tril(triangular, -1), 0, atol=2e-13)
    assert np.min(np.diag(triangular)) > 0
    if any(x-y < t for x, y in zip(values, values[1:])):
        assert induced.shape[1] > induced.shape[0]
    actual = embed.T @ src @ src.T @ embed
    for schedule in (list(factors), list(reversed(factors))):
        expected = eye
        for pair in schedule:
            expected = factors[pair][0] @ expected
        np.testing.assert_allclose(actual, expected, atol=4e-13, rtol=0)
    if k == 3 and t == 2:
        x, y = factors[0, 1][0], factors[1, 2][0]
        assert np.linalg.norm(x @ y-y @ x) > .01


def test_two_overlapping_squares():
    """All six channels at p=t=2, with zero modes counted by dimension."""
    start, end = (1, 1), (3, 3, 2, 2)
    selected = [i for i, path in enumerate(paths(start, end)) if path[4] == (3, 3)]
    columns = []
    for w in _words((4, 4)):
        order = tuple(sorted(range(8), key=w.__getitem__))
        columns.append(action(start, end, order)[:, selected])
    chart = np.hstack(columns)
    assert chart.shape[1] == 280
    expected = []
    for u in range(3):
        for v in range(u+1):
            mu = tuple(x for x in (2+u, 2+v, 2-v, 2-u) if x)
            denominator = prod(3+c-r for r in range(2) for c in range(2))
            numerator = prod(3-c+r for r, width in enumerate(mu)
                             for c in range(width) if c >= 2 or r >= 2)
            expected.extend([numerator/denominator]*dim(mu))
    np.testing.assert_allclose(np.linalg.eigvalsh(chart.T @ chart), sorted(expected),
                               atol=2e-13, rtol=0)
