"""Complement a mixed open grid into one skew block exchange.

The finite-height computation uses ordinary ribbon exchanges, independent
of the claimed limiting decomposition. The only remaining signed grid on
input is the much smaller, closed transform of the reversed matching.
"""

from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from math import prod, sqrt

import numpy as np

if __package__:
    from .double_pieri import grid_column
    from .fused_frontier import _initial, _step, schedules
    from .strip_exchange import exchange, ribbons
else:
    from double_pieri import grid_column
    from fused_frontier import _initial, _step, schedules
    from strip_exchange import exchange, ribbons


def _lift(k, future, u, v, height):
    # u remaining V runs and v remaining H runs.
    assert len(k) <= height-v and len(future) <= v and max(future, default=0) <= u
    top = tuple(u+a for a in k+(0,)*(height-v-len(k)))
    bottom = tuple(u-a for a in reversed(future+(0,)*(v-len(future))))
    return tuple(a for a in top+bottom if a)


def _phase(path, begin, end, height):
    rows = [a+(0,)*(height-len(a)) for a in path[begin:end+1]]
    return (-1)**sum(i for a, b in zip(rows, rows[1:])
                     for i, (x, y) in enumerate(zip(a, b), 1) if x == y)


def _pending(mask, p, q):
    # Reverse both axes so prefix rectangles describe unprocessed suffixes.
    table = tuple(tuple((mask >> (i*q+j)) & 1 for j in reversed(range(q)))
                  for i in reversed(range(p)))
    left = tuple((sum(row), -1) for row in table)
    right = tuple((sum(col), 1) for col in zip(*table))
    return tuple(row[0] for row in reversed(left)), grid_column(table, left, right)


def _embed(basis, h, k, height, *, outgoing=False, phases=True):
    p, q = len(h), len(k)
    images = defaultdict(lambda: np.zeros(len(basis)))
    for index, (path, mask) in enumerate(basis):
        if outgoing:
            assert not mask
            coords = [(0, j) for j in reversed(range(q+1))]+[(i, 0) for i in range(1, p+1)]
            cells = tuple(_lift(a, (), u, v, height)
                          for a, (u, v) in zip(path, coords, strict=True))
            images[cells, 0][index] = _phase(cells, q, q+p, height) if phases else 1.
        else:
            coords = [(i, q) for i in range(p+1)]+[(p, j) for j in reversed(range(q))]
            hits, transform = _pending(mask, p, q)
            parity = (-1)**sum(x*(y-1) for x, y in zip(hits, h))
            for (vertical, horizontal), amp in transform.items():
                future = ((),)+vertical+horizontal[:-1][::-1]+((),)
                cells = tuple(_lift(a, b, u, v, height)
                              for a, b, (u, v) in zip(path, future, coords, strict=True))
                phase = _phase(cells, 0, p, height)*parity if phases else 1.
                images[cells, 0][index] += phase*amp
    return tuple(images), np.array(list(images.values()))


def _limit_cauchy(x, y, d):
    """Leading factors of the ribbon residues as the spacer grows.

    The test spacer must already separate the two groups. The calculation
    never calls the two signed growth cells or matches their labels.
    """
    def top(label):
        return label > -d//2

    assert sum(map(top, x)) == sum(map(top, y))+1

    def weight(q, same, opposite):
        a = prod(abs(q-p) for p in opposite if top(p) == top(q))
        b = prod(abs(q-p) for p in same if top(p) == top(q) and p != q)
        return sqrt(a/b)

    u = [weight(q, x, y) for q in x]
    v = [weight(p, y, x) for p in y]
    return np.array([[a*b/(q-p) if top(q) == top(p) else (a*b if top(q) else 0.)
                      for p, b in zip(y, v)] for q, a in zip(x, u)])


@lru_cache(maxsize=256)
def _limit_cross(a, c, length, d):
    e = exchange(a, c, length)
    r = ribbons(a, c)
    one = _limit_cauchy(tuple(t+1 for t in r.high), r.low, d)
    choices = tuple(combinations(range(len(r.low)), length-len(r.up_start)))
    u = np.array([[i*j*np.linalg.det(one[np.ix_(x, y)])
                   for j, y in zip(e.col_phases, choices)]
                  for i, x in zip(e.row_phases, choices)])
    return e.horizontal, e.vertical, u


def _advance(panel, transformed, pos, length, d):
    rows = defaultdict(lambda: np.zeros(transformed.shape[1]))
    for (path, _), vector in zip(panel, transformed):
        a, b, c = path[pos-1:pos+2]
        outs, ins, u = _limit_cross(a, c, length, d)
        for new, value in zip(outs, u[:, ins.index(b)]):
            rows[path[:pos]+(new,)+path[pos+1:], 0] += value*vector
    return tuple(rows), np.array(list(rows.values()))


def compare(h, k, r, s, d, *, order=None, phases=True, limit=False):
    """Return an open grid and its finite-height or limiting panel realization."""
    p, q = len(h), len(k)
    height = d+q
    if order is None:
        order = schedules(p, q)[0]
    source = tuple(sorted(_initial(h, k, r, s, True)))
    if not source:
        raise ValueError('empty signed sector')
    grid = source
    original = np.eye(len(source))
    panel, transformed = _embed(source, h, k, height, phases=phases)
    np.testing.assert_allclose(transformed.T @ transformed, original, atol=1e-12)
    for i, j in order:
        pos = p-i+j
        bit = 1 << (i*q+j)
        grid, step = _step(grid, pos, bit, True, h[i])
        original = step @ original
        if limit:
            panel, transformed = _advance(panel, transformed, pos, height-h[i], d)
        else:
            panel, swap = _step(panel, pos, bit, False, height-h[i])
            transformed = swap @ transformed
    image, unembed = _embed(grid, h, k, height, outgoing=True, phases=phases)
    assert set(image) == set(panel)
    aligned = np.array([transformed[panel.index(x)] for x in image])
    return original, unembed.T @ aligned


if __name__ == '__main__':
    for h, k, r, s in [
        ((1,), (1,), (2, 1), (2, 1)),
        ((1, 1), (1, 1), (), ()),
        ((2, 1), (2, 1), (2, 1), (2, 1)),
        ((1, 2), (1, 1, 1), (2,), (2,)),
    ]:
        for d in (8, 32, 128):
            a, b = compare(h, k, r, s, d)
            print(h, k, r, s, d, len(a), np.linalg.norm(a-b, 2))
