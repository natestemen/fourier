"""Signed singleton expansion and carrier replacement for determinant tails."""

from itertools import permutations
from math import factorial, sqrt

import numpy as np
import pytest

from experiments.collective_reset import _closed, _columns, _lengths
from experiments.pieri_stream import difference, skew_weight, transpose
from experiments.streaming_induction import add_row, partitions, tableaux
from experiments.strip_lift import orbit, representation


def _grid(theta, outer, runs):
    prefix = _columns(theta, theta[0] if theta else 0)
    masks, cuts, matrix = _closed(_lengths(prefix)+runs, outer)
    columns = {}
    highest = tuple(outer[:i] for i in range(len(outer)+1))
    for cut, row in zip(cuts, matrix, strict=True):
        path = cut[len(outer):][::-1]
        if cut[:len(outer)+1] == highest and path[:len(prefix)] == prefix:
            columns[path[len(prefix)-1:]] = row
    return masks, columns


def _wedge(mask, rank, old, runs):
    """Expand occupations into ordered singleton slots, positive on increasing lists."""
    result = {mask & ((1 << (rank*old))-1): 1.}
    offset = old
    for r, count in enumerate(runs, old):
        columns = [j for j in range(rank) if mask & (1 << (rank*r+j))]
        assert len(columns) == count
        updated = {}
        for seq in permutations(columns):
            inv = sum(x > y for i, x in enumerate(seq) for y in seq[i+1:])
            bits = sum(1 << (rank*(offset+k)+j) for k, j in enumerate(seq))
            for partial, value in result.items():
                updated[partial | bits] = value * (-1)**inv / sqrt(factorial(count))
        result = updated
        offset += count
    return result


def _products(chain, runs):
    weight, start = 1., 0
    cut = [chain[0]]
    for h in runs:
        contents = tuple(difference(chain[j], chain[j+1])[0] for j in range(start, start+h))
        start += h
        cut.append(chain[start])
        if len(set(contents)) < h:
            return (), 0.
        weight *= skew_weight(contents, -1)
    return tuple(cut), weight


@pytest.mark.parametrize("theta,rank,shift", [
    ((2, 1), 3, 1),  # Three disconnected boxes, two copies of [2,1].
    ((2,), 2, 2),
    ((1,), 2, 2),
    ((), 2, 2),
])
def test_determinant_reseed(theta, rank, shift):
    outer = tuple(x+shift for x in theta+(0,)*(rank-len(theta)))
    m = rank*shift
    old = theta[0] if theta else 0
    masks, full = _grid(theta, outer, (1,)*m)
    pos = {x: i for i, x in enumerate(masks)}
    words, skew = orbit(theta, m, outer)
    paths = []
    for word in words:
        chain = [theta]
        for row in word:
            chain.append(add_row(chain[-1], row))
        paths.append(tuple(chain))
    target = np.stack([full[path] for path in paths], axis=1)
    group = tuple(permutations(range(1, m+1)))
    physical = np.zeros((len(group), len(masks), len(masks)))
    for k, g in enumerate(group):
        for i, mask in enumerate(masks):
            moved = mask & ((1 << (rank*old))-1)
            for j, dest in enumerate(g):
                block = (mask >> (rank*(old+j))) & ((1 << rank)-1)
                moved |= block << (rank*(old+dest-1))
            physical[k, pos[moved], i] = 1.
    np.testing.assert_allclose(physical @ target, target @ skew, atol=1e-13, rtol=0)

    restored = np.zeros_like(target)
    for beta in map(tuple, partitions(m)):
        runs = transpose(beta)
        index = tuple(r for h in runs for r in range(1, h+1))
        s = tableaux(beta).index(index)
        reps = np.array([representation(beta, g) for g in group])
        units = reps.shape[1]/len(group)*reps[:, s, :]
        save = np.einsum("gj,gxy->jxy", units, skew)
        multiplicity = round(np.trace(save[s]))
        if m == 3 and beta == (2, 1):
            assert multiplicity == 2
        if not multiplicity:
            continue
        assert len(runs) <= outer[0] and max(runs) <= rank
        packed, columns = _grid(theta, outer, runs)
        expansion = np.zeros((len(masks), len(packed)))
        for j, mask in enumerate(packed):
            for expanded, coeff in _wedge(mask, rank, old, runs).items():
                expansion[pos[expanded], j] = coeff
        via = np.zeros_like(target)
        for j, path in enumerate(paths):
            chain, coeff = _products(path, runs)
            if chain in columns:
                via[:, j] = coeff * (expansion @ columns[chain])
        np.testing.assert_allclose(via @ save, target @ save, atol=1e-13, rtol=0)
        restore = np.einsum("gj,gxy->jyx", units, physical)
        restored += np.sum(restore @ via @ save, axis=0)
    np.testing.assert_allclose(restored, target, atol=1e-13, rtol=0)
