"""Independent small-grid and mass checks for docs/qft/routing/dense-flow.md."""

from bisect import bisect_right
from itertools import combinations
from math import comb, prod, sqrt
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from fused_frontier import _initial, _step, schedules  # noqa: E402
from pieri_stream import strip  # noqa: E402


def _padded(shape, size):
    assert len(shape) <= size
    return shape + (0,)*(size-len(shape))


def _slacks(v, h, start, end, offset):
    return [sum(min(x, a) for x in v) - sum(start[:a]) + sum(end[:a])
            - sum(h[:max(a-offset, 0)]) for a in range(offset+len(h)+1)]


def _check_frontier(state, order, v, h, offset):
    """Compare all conserved cuts with their nonnegative decompositions."""
    path, mask = state
    p, q = len(v), len(h)
    size = offset+q
    assert len(order) == p+q
    slacks = _slacks(v, h, path[0], path[-1], offset)
    assert slacks[0] == slacks[-1] == 0 and min(slacks) == 0
    charges = [0]*(size+1)
    cost = extra = occupied = crossed = 0
    for index, (side, run) in enumerate(order):
        left, right = (_padded(x, size) for x in path[index:index+2])
        if side == "V":
            take = [x-y for x, y in zip(left, right)]
            assert not any(take[offset+crossed:])
            row = [(mask >> (run*q+j)) & 1 for j in range(q)]
            assert not any(row[:crossed])
            word = take[:offset+crossed] + row[crossed:]
            assert sum(word) == v[run] and set(word) <= {0, 1}
            for a in range(size+1):
                charges[a] += min(v[run], a)-sum(word[:a])
            extra += sum(word[v[run]:])
            cost += sum(abs(i-v[run]) for i, bit in enumerate(word, 1)
                        if bit != (i <= v[run]))
        else:
            assert run == crossed
            crossed += 1
            stop = offset+crossed
            take = [y-x for x, y in zip(left, right)]
            assert not any(take[stop:]) and min(take) >= 0
            assert sum(take)+sum((mask >> (i*q+run)) & 1 for i in range(p)) == h[run]
            for a in range(stop):
                charges[a] += sum(take[:a])
            occupied += sum(x > 0 for x in take[:stop-1])
            cost += sum((stop-i)*x for i, x in enumerate(take, 1))
    assert charges == slacks and cost == sum(slacks)
    assert extra**2 <= p*cost and occupied**2 <= 2*q*cost


def _residues(nodes, others):
    return {x: prod(abs(x-y) for y in others)/prod(abs(x-y) for y in nodes if y != x)
            for x in nodes}


def _sparse_column(neighbors, hit, size):
    """Encode only selected free rows and reconstruct with forced-row signs."""
    left, valley, right = (_padded(shape, size) for shape in neighbors)
    delta = [y-x for x, y in zip(left, right)]
    v = [x-y for x, y in zip(left, valley)]
    forced = {i for i, val in enumerate(delta) if val == -1}
    selected = [i for i in reversed(range(size)) if v[i] and i not in forced]
    degree = len(selected)+hit
    assert degree == sum(v)+hit-len(forced)
    assert degree <= 1+sum(x != y for x, y in zip(valley, right))
    assert [int(i in forced or i in selected) for i in range(size)] == v
    assert [valley[i]+v[i]+delta[i] for i in range(size)] == list(right)
    raw_x = [width-i for i, width in enumerate(right+(0,))]
    raw_y = [width-i-1 for i, width in enumerate(left)]
    free_x, free_y = set(raw_x)-set(raw_y), set(raw_y)-set(raw_x)
    alpha, beta = _residues(free_x, free_y), _residues(free_y, free_x)
    for rows in combinations(sorted(free_x), degree):
        output = [raw_x.index(x) for x in rows]
        sign = (-1)**sum(i > j for i in selected+output for j in forced)
        submatrix = np.empty((degree, degree))
        for r, x in enumerate(rows):
            for c, i in enumerate(selected):
                y = raw_y[i]
                submatrix[r, c] = sqrt(alpha[x]*beta[y])/(x-y)
            if hit:
                submatrix[r, -1] = sqrt(alpha[x])
        peak = [val+int(i in forced or i in output) for i, val in enumerate(right+(0,))]
        assert peak[-1] == 0
        yield tuple(val for val in peak if val), sign*np.linalg.det(submatrix)


@pytest.mark.parametrize("v,h,start,end,offset", [
    ((2, 1), (1, 2), (3, 2, 1), (3, 2, 1), 3),
    ((2, 2), (1, 1, 2), (2, 1), (2, 1), 2),
    ((2, 1, 1), (2, 1), (2, 1), (2,), 4),
    ((1, 2, 2), (2, 1, 2), (), (), 0),
    ((0, 1), (1, 0), (1,), (1,), 1),
])
def test_all_frontiers_and_signed_sparse_cell_columns(v, h, start, end, offset):
    p, q = len(v), len(h)
    for sweep in schedules(p, q):
        basis = tuple(_initial(v, h, start, end, True))
        assert basis
        order = [("V", i) for i in reversed(range(p))]+[("H", j) for j in range(q)]
        for state in basis:
            _check_frontier(state, order, v, h, offset)
        for i, j in sweep:
            pos, bit = p-i+j, 1 << (i*q+j)
            assert order[pos-1:pos+1] == [("V", i), ("H", j)]
            order[pos-1:pos+1] = reversed(order[pos-1:pos+1])
            dest, reference = _step(basis, pos, bit, True, v[i])
            positions = {state: t for t, state in enumerate(dest)}
            actual = np.zeros_like(reference)
            for column, (path, mask) in enumerate(basis):
                for middle, amp in _sparse_column(path[pos-1:pos+2], int(bool(mask & bit)),
                                                  offset+q):
                    key = path[:pos]+(middle,)+path[pos+1:], mask & ~bit
                    actual[positions[key], column] = amp
            np.testing.assert_allclose(actual, reference, atol=2e-14, rtol=0)
            basis = dest
            for state in basis:
                _check_frontier(state, order, v, h, offset)


@pytest.mark.parametrize("k", [4, 8, 16, 64])
def test_dense_family_and_half_regular_obstruction(k):
    s = k//4
    start, end = (k+s,)*k, (s+1,)+(s,)*(2*k-1)
    v = [k+j for j in range(1, k, 2) for _ in range(2)]
    table = [[int(j < x-k) for j in range(k)] for x in v]
    for j in range(1, k-1, 2):
        i = j-1+(j//2 % 2)
        table[i][j-1:j+1] = [0, 1]
    assert sum(map(sum, table)) == k*k//2
    assert [x-sum(row) for x, row in zip(v, table)] == [k]*k
    h = [s+sum(column) for column in zip(*table)]
    h[-1] += 1
    path = [(s+k-i,)*k for i in range(k+1)]+[(s,)*(k+j) for j in range(1, k)]+[end]
    for i in range(k):
        assert strip(path[i+1], path[i], -1)
        assert strip(path[k+i], path[k+i+1], 1)
    mask = sum(bit << (i*k+j) for i, row in enumerate(table) for j, bit in enumerate(row))
    order = [("V", i) for i in reversed(range(k))]+[("H", j) for j in range(k)]
    _check_frontier((path, mask), order, v, h, k)
    assert _slacks(v, h, start, end, k) == (
        [0]+[1]*k+[1+int(j % 2 and j < k-1) for j in range(1, k)]+[0])
    assert sum(_slacks([k//2]*k, [k//2]*k, (), (), 0)) == k**3//8


def _cover(size, start, stop):
    """Dyadic decomposition of a half-open rank interval, with heap indexing."""
    a, b = size+start, size+stop
    while a < b:
        if a % 2:
            yield a
            a += 1
        if b % 2:
            b -= 1
            yield b
        a, b = a//2, b//2


def _shift(moments, offset):
    return [sum(comb(d, i)*offset**(d-i)*moments[i] for i in range(d+1))
            for d in range(len(moments))]


def _moment_queries(initial, updates, count):
    """Build node records only at local or descendant changes."""
    size = len(initial)
    assert size & (size-1) == 0
    shifts = [{0: 0} for _ in range(2*size)]
    records = [{} for _ in range(2*size)]

    def read(table, t):
        return table[max(s for s in table if s <= t)]

    for t, batch in enumerate(updates, 1):
        for a, b, delta in batch:
            for node in _cover(size, a, b):
                shifts[node][t] = read(shifts[node], t)+delta
    for node in reversed(range(1, 2*size)):
        times = set(shifts[node])
        if node < size:
            left, right = records[2*node:2*node+2]
            times.update(left, right)
        for t in times:
            if node >= size:
                vec = [initial[node-size]**i for i in range(count)]
            else:
                vec = [a+b for a, b in zip(read(left, t), read(right, t))]
            records[node][t] = _shift(vec, read(shifts[node], t))
    assert sum(map(len, records)) <= 2*size+size.bit_length()*sum(len(s)-1 for s in shifts)

    def query(t, a, b):
        vec = [0]*count
        for node in _cover(size, a, b):
            offset, ancestor = 0, node//2
            while ancestor:
                offset += read(shifts[ancestor], t)
                ancestor //= 2
            vec = [x+y for x, y in zip(vec, _shift(read(records[node], t), offset))]
        return vec

    return query


def test_versioned_moments_include_ancestor_shifts_and_repeated_events():
    initial = list(range(120, -40, -10))
    updates = [[(0, 16, 1)], [(1, 10, -1), (3, 5, 2)], [(4, 8, 2), (4, 8, -1)],
               [(9, 14, 3), (7, 15, -1)], [], [(0, 16, -3)], [(14, 15, 1)]]
    query = _moment_queries(initial, updates, 8)
    direct = initial[:]
    for t, batch in enumerate([[]]+updates):
        for a, b, delta in batch:
            for i in range(a, b):
                direct[i] += delta
        # Individual point reads supply the keys for monotone search.
        keys = [-query(t, i, i+1)[1] for i in range(len(direct))]
        assert keys == sorted(-x for x in direct)
        for lo, hi in combinations(range(-60, 150, 8), 2):
            a, b = bisect_right(keys, -hi), bisect_right(keys, -lo)
            assert query(t, a, b) == [sum(x**d for x in direct if lo <= x < hi)
                                      for d in range(8)]


@pytest.mark.parametrize("raw_x,raw_y", [
    ((8, 5, 3, 2, -1, -3), (8, 4, 2, 0, -2)),
    ((6, 5, 4, 3, 2), (5, 4, 3, 2)),
    ((11, 7, 1, -2), (9, 4, 0)),
])
def test_two_measures_by_integrating_raw_products(raw_x, raw_y):
    """Check both reciprocal formulas, ties and the exact two omitted tails."""
    x, y = set(raw_x)-set(raw_y), set(raw_y)-set(raw_x)
    measures = [_residues(x, y), _residues(y, x)]
    c = sum(raw_y)-sum(raw_x)
    # Closed Newton-Cotes of degree six on each subdivision.
    panels = 2.**np.arange(-8, 8)[:, None, None]
    nodes = (np.arange(32)[None, :, None]+np.arange(7)/6)/32
    u = panels*(1+nodes)
    weights = panels*np.array([41, 216, 27, 272, 27, 216, 41])/(32*840)
    previous = None
    for i in range(-5, 14):
        cut = i+0.5
        z = cut+1j*u
        f = prod(z-r for r in raw_y)/prod(z-r for r in raw_x)
        results = []
        for values, masses in zip((f, z+c-1/f), measures):
            integral = np.sum(values.real*weights)
            for r, mass in masses.items():
                integral += mass*(np.arctan(2.**-8/(cut-r))+np.arctan((cut-r)/256))
            results.append(integral/np.pi)
        if previous is not None:
            np.testing.assert_allclose(np.subtract(results, previous),
                                       [m.get(i, 0) for m in measures], atol=5e-11, rtol=0)
        previous = results
