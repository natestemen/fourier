"""Dense references for sparse tilted frontiers, with coherent hit labels."""

from collections import defaultdict
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from fused_frontier import _initial, _step  # noqa: E402


def _row(shape, i):
    return shape[i] if i < len(shape) else 0


def _diff(left, right):
    return tuple(_row(left, i)-_row(right, i) for i in range(max(len(left), len(right))))


def _charges(label, order, selected, cells, n, grid):
    path, pending = label
    charge = 0
    touch = {('v', i) for i, _ in cells} | {('h', j) for _, j in cells}
    for index, pair in enumerate(order):
        if pair not in touch:
            continue
        gains = _diff(path[index+1], path[index])
        if grid and pair[0] == 'v':
            gains = tuple(-a for a in gains)
        inside = sum(_row(gains, i) for i in selected)
        if grid:
            charge += sum(gains)-inside if pair[0] == 'v' else inside
        else:
            charge += len(selected)-inside if pair[0] == 'v' else sum(gains)-inside
    return charge+sum((pending >> (n*i+j)) & 1 for i, j in cells)


def _deterministic(label, cells, n):
    """Move the two lists retaining each run's entire increment vector."""
    path, pending = label
    path = list(path)
    for i, j in cells:
        pos = n-i+j
        assert not pending & (1 << (n*i+j))
        a, b, c = path[pos-1:pos+2]
        target = [_row(a, k)+_row(c, k)-_row(b, k)
                  for k in range(max(map(len, (a, b, c))))]
        assert target == sorted(target, reverse=True)
        assert min(target, default=0) >= 0
        path[pos] = tuple(t for t in target if t)
    return tuple(path), pending


def _run_tiles(start, v, grid, selected, d, t):
    n = len(v)
    order = [('v', i) for i in reversed(range(n))]+[('h', j) for j in range(n)]
    state = {word: col for word, col in zip(start, np.eye(len(start)))}
    inactive = switched = 0
    for diagonal in range(2*(n//t)-1):
        tiles = [list(product(range(i, i+t), range(j, j+t)))
                 for i, j in product(range(0, n, t), repeat=2) if i+j == diagonal*t]
        ranks = set()
        for word in state:
            values = [_charges(word, order, selected, tile, n, grid) for tile in tiles]
            assert all(k >= 0 for k in values) and sum(values) <= d
            sort = sorted(range(len(tiles)), key=lambda k: -values[k])
            ranks.add(tuple(sort))
            assert all(values[k] <= d//(j+1) for j, k in enumerate(sort))
        switched += len(ranks) > 1
        # Disjoint tiles commute within one layer. Check conservation through
        # every tile, so the final sort can be cleared from outgoing charges.
        for tile in tiles:
            new_order = order[:]
            for i, j in tile:
                pos = n-i+j
                assert new_order[pos-1:pos+1] == [('v', i), ('h', j)]
                new_order[pos-1:pos+1] = [('h', j), ('v', i)]
            buckets = defaultdict(list)
            for word in state:
                buckets[_charges(word, order, selected, tile, n, grid)].append(word)
            following = {}
            for defect, words in buckets.items():
                if not defect:
                    inactive += len(words)
                    outputs = [_deterministic(word, tile, n) for word in words]
                    rows = [state[word] for word in words]
                else:
                    outputs = words
                    rows = np.stack([state[word] for word in words])
                    for i, j in tile:
                        outputs, op = _step(outputs, n-i+j, 1 << (n*i+j), grid, v[i])
                        rows = op @ rows
                for word, row in zip(outputs, rows, strict=True):
                    assert _charges(word, new_order, selected, tile, n, grid) == defect
                    assert word not in following
                    following[word] = row
            order, state = new_order, following
    return state, inactive, switched


@pytest.mark.parametrize("grid,r,s,n,t,d", [
    (True, (3, 2), (5,), 2, 2, 0),
    (True, (3, 2), (4, 1), 2, 1, 1),
    (True, (5, 4), (8, 1), 4, 2, 1),
    (True, (4, 3), (6, 1), 4, 2, 2),
    (False, (), (4, 1, 1), 2, 2, 0),
    (False, (), (3, 2, 1), 2, 1, 1),
    (False, (), (7, 2, 2, 1), 4, 2, 1),
    (False, (), (7, 3, 2), 4, 2, 1),
])
def test_conserved_tile_charges_and_zero_skip(grid, r, s, n, t, d):
    v, h = (1 if grid else 2,)*n, (1,)*n
    diff = _diff(s, r)
    selected = {i for i, x in enumerate(diff) if (x < 0 if grid else x > n)}
    assert d == sum(h)-sum(max(0, x-(0 if grid else n)) for x in diff)
    start = tuple(sorted(_initial(v, h, r, s, grid)))
    assert start
    if grid and d:
        assert any(mask for _, mask in start) and any(not mask for _, mask in start)
    actual, inactive, switched = _run_tiles(start, v, grid, selected, d, t)
    assert inactive
    if grid and d and n == 4:
        assert switched
    end, expected = start, np.eye(len(start))
    # Ordinary column order never tests a defect or reorders by charge.
    for j, i in product(range(n), repeat=2):
        end, op = _step(end, n-i+j, 1 << (n*i+j), grid, v[i])
        expected = op @ expected
    assert set(actual) == set(end)
    np.testing.assert_allclose(np.stack([actual[y] for y in end]), expected, atol=2e-13)


def test_long_strips_one_defect():
    n = 2
    r, s = (3, 2, 2, 1), (4, 4)
    v = (n,)*n
    start = tuple(sorted(_initial(v, v, r, s, True)))
    assert {mask for _, mask in start} == {0, 1, 2, 4, 8}
    actual, inactive, switched = _run_tiles(start, v, True, {2, 3}, 1, 1)
    assert inactive and switched
    end, expected = start, np.eye(len(start))
    for j, i in product(range(n), repeat=2):
        end, op = _step(end, n-i+j, 1 << (n*i+j), True, v[i])
        expected = op @ expected
    np.testing.assert_allclose(np.stack([actual[y] for y in end]), expected, atol=2e-13)
