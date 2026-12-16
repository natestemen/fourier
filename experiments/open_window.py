"""Boundary gauges for complementation of an arbitrary open mixed grid."""

from math import comb
import numpy as np

if __package__:
    from .fused_frontier import _initial, _step, schedules
else:
    from fused_frontier import _initial, _step, schedules


def complement(shape, width, height):
    assert len(shape) <= height and (not shape or shape[0] <= width)
    return tuple(width-t for t in reversed(shape+(0,)*(height-len(shape))) if t < width)


def row_sum(shape):
    return sum(i*a for i, a in enumerate(shape, 1))


def swap_input(label, p, q, width, height):
    path, mask = label
    vertices = [(i, 0) for i in reversed(range(p+1))]+[(0, j) for j in range(1, q+1)]
    mapped = tuple(complement(s, width+i, height+j)
                   for s, (i, j) in zip(path, vertices, strict=True))
    return mapped, mask ^ ((1 << (p*q))-1)


def swap_output(label, p, q, width, height):
    path, mask = label
    assert not mask
    vertices = [(p, j) for j in range(q+1)]+[(i, q) for i in reversed(range(p))]
    mapped = tuple(complement(s, width+i, height+j)
                   for s, (i, j) in zip(path, vertices, strict=True))
    return mapped, 0


def in_phase(label, v, q, height):
    path, mask = label
    p = len(v)
    exponent = p*(height*q+comb(q, 2))+row_sum(path[0])-row_sum(path[p])
    for i, length in enumerate(v):
        hits = (mask >> (q*i) & ((1 << q)-1)).bit_count()
        old = length-hits
        exponent += q*length + (height+1)*hits - comb(length+1, 2) + comb(old+1, 2)
    return (-1)**exponent


def out_phase(label, q):
    path, _ = label
    return (-1)**(row_sum(path[q])-row_sum(path[-1]))


def evolve(basis, v, q, order_index):
    u = np.eye(len(basis))
    for i, j in schedules(len(v), q)[order_index]:
        basis, step = _step(basis, len(v)-i+j, 1 << (i*q+j), True, v[i])
        u = step @ u
    return basis, u


def verify(r, s, v, h, width=None, height=None, order_index=0):
    p, q = len(v), len(h)
    if width is None:
        width = s[0] if s else 0
    if height is None:
        height = len(r)
    start = tuple(sorted(_initial(v, h, r, s, True)))
    assert start
    other = tuple(swap_input(x, p, q, width, height) for x in start)
    assert len(set(other)) == len(start)
    assert all(swap_input(y, p, q, width, height) == x for x, y in zip(start, other))
    end, u = evolve(start, v, q, order_index)
    final, transformed = evolve(other, tuple(height+q-a for a in v), q, order_index)
    pos = {x: i for i, x in enumerate(final)}
    aligned = transformed[[pos[swap_output(x, p, q, width, height)] for x in end]]
    incoming = np.array([in_phase(x, v, q, height) for x in start])
    outgoing = np.array([out_phase(x, q) for x in end])
    predicted = outgoing[:, None] * u * incoming[None, :]
    assert len(start) == len(end) == len(final)
    return start, u, aligned, predicted


def staircase_path(k, length):
    """Remove in descending diagonals, then reverse the resulting path."""
    shape = list(range(k, 0, -1))
    deleted = []
    for size in range(k, 0, -1):
        for i in range(size):
            if len(deleted) == length:
                return tuple(a for a in shape if a), tuple(reversed(deleted))
            deleted.append((i+1, shape[i]))
            shape[i] -= 1
    assert len(deleted) == length
    return (), tuple(reversed(deleted))


def staircase_input(table, r):
    """Endpoints and two old chains for an arbitrary bounded-degree table."""
    k = len(table)
    assert k >= 4*r and all(len(row) == k for row in table)
    rows = [r-sum(row) for row in table]
    cols = [r-sum(col) for col in zip(*table)]
    assert min(rows+cols) >= 0 and sum(rows) == sum(cols)
    old, cells = staircase_path(k, sum(rows))

    def fill(steps):
        chain, t = [old], 0
        shape = list(old)+(k-len(old))*[0]
        for count in steps:
            block = cells[t:t+count]
            assert len({i for i, _ in block}) == len({j for _, j in block}) == count
            for i, j in block:
                assert shape[i-1] == j-1
                shape[i-1] += 1
            chain.append(tuple(a for a in shape if a))
            t += count
        return tuple(chain)

    return fill(rows), fill(cols)
