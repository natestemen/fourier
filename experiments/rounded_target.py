"""Exact labels and dense multiplication for the two rounded exterior endpoints."""

import numpy as np

if __package__:
    from .fused_frontier import _initial, _step, schedules
    from .open_window import evolve
    from .pieri_stream import transpose
else:
    from fused_frontier import _initial, _step, schedules
    from open_window import evolve
    from pieri_stream import transpose


def outside(shape, multiple, vertical=True):
    lengths = shape if vertical else transpose(shape)
    target = tuple((v + multiple-1)//multiple*multiple for v in lengths)
    extra = max((b-a for a, b in zip(lengths, target, strict=True)), default=0)
    result = []
    for step in range(extra+1):
        row = tuple(min(v+step, w) for v, w in zip(lengths, target, strict=True))
        result.append(row if vertical else transpose(row))
    return tuple(result)


def bulk(shape, side):
    """Column prefix, long rows and remaining lower columns."""
    assert sum(shape) <= side*side
    first = tuple(min(v, side) for v in shape[:side])
    top = shape[:side]
    a = transpose(first)
    b = tuple(v-side for v in top if v > side)
    c = transpose(shape[side:])
    return first, a, b, c


def check(southwest, northeast, vertical, horizontal, multiple):
    v = outside(southwest, multiple)
    h = outside(northeast, multiple, False)
    rows = vertical + tuple(sum(b)-sum(a) for a, b in zip(v, v[1:]))
    cols = horizontal + tuple(sum(b)-sum(a) for a, b in zip(h, h[1:]))
    p, q = len(vertical), len(horizontal)
    start = tuple(sorted(_initial(vertical, horizontal, southwest, northeast, True)))
    assert start
    expected_end, expected = evolve(start, vertical, q, 0)
    enlarged = tuple(sorted(_initial(rows, cols, v[-1], h[-1], True)))
    where = {label: i for i, label in enumerate(enlarged)}
    indices = []
    for path, mask in start:
        padded = sum(((mask >> (i*q+j)) & 1) << (i*len(cols)+j)
                     for i in range(p) for j in range(q))
        indices.append(where[v[:0:-1]+path+h[1:], padded])
    oracle_end, oracle = evolve(enlarged, rows, len(cols), 2)
    order = schedules(len(rows), len(cols))[1]
    inside = [(i, j) for i, j in order if i < p and j < q]
    outside_cells = [(i, j) for i, j in order if i >= p or j >= q]
    basis = enlarged
    inverse = np.eye(len(oracle_end))
    for i, j in inside:
        basis, _ = _step(basis, len(rows)-i+j, 1 << (i*len(cols)+j), True, rows[i])
    frontier = basis
    for i, j in outside_cells:
        basis, step = _step(basis, len(rows)-i+j, 1 << (i*len(cols)+j), True, rows[i])
        inverse = inverse @ step.T
    assert basis == oracle_end
    actual = inverse @ oracle[:, indices]
    target = np.zeros_like(actual)
    for i, (path, mask) in enumerate(expected_end):
        assert not mask
        target[frontier.index((v[:0:-1]+path+h[1:], 0))] = expected[i]
    return actual, target, frontier
