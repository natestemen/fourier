"""Separated horizontal windows, compared to the actual signed letter stream.

The window contains only old letters. The reference assumes no row or
column coalescences and no detours. The formula in docs/qft/induction/batched-induction.md
is a statement about entries, not a prescription to postselect a product.
"""

from itertools import combinations
from math import prod, sqrt

import numpy as np

if __package__:
    from .pieri_stream import add_content, add_row, fused_block, remove_row, step
else:
    from pieri_stream import add_content, add_row, fused_block, remove_row, step


def separated_shapes(k):
    """k old corners, k+1 emitted corners. Horizontal slack on both sides."""
    if k < 1:
        raise ValueError("need a positive rank")
    end = tuple(8*i for i in range(k, 0, -1))
    return end, tuple(x+3 for x in end)


def actual(end, start, old, emitted):
    if len(old) != len(emitted):
        raise ValueError("length mismatch")
    initial = end
    for p in reversed(old):
        initial = remove_row(initial, p)
    amp = 1.
    for p, q in zip(old, emitted):
        initial, start, _, weight = next(z for z in step(initial, start, p, 1) if z[2] == q)
        amp *= weight
    assert initial == end
    return amp


def factors(end, start, old, emitted):
    """Return baseline product, input/output reweighting, and mixed factor."""
    if len(old) != len(emitted) or len(set(old)) != len(old) or len(set(emitted)) != len(old):
        raise ValueError("require equal lengths and no row repeated on either side")
    rows, cols, a = fused_block(end, start, 1)
    y = [end[p-1]-p for p in old]
    x = [add_content(start, q) for q in emitted]
    baseline = prod(a[rows.index(q), cols.index(p)] for p, q in zip(old, emitted))
    separate = mixed = 1.
    for i, j in combinations(range(len(old)), 2):
        dx, dy = x[j]-x[i], y[i]-y[j]
        separate *= sqrt(dx/(dx-1) * dy/(dy+1))
        mixed *= 1 + 1/(x[i]-y[j])
    return baseline, separate, mixed


def mixed_kernel(k):
    end, start = separated_shapes(k)
    y = np.array([w-i for i, w in enumerate(end, 1)])
    x = np.array([add_content(start, i) for i in range(1, k+1)])
    return 1. + 1./(x[:, None]-y)
