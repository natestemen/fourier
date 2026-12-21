"""Scalar cut tests for clearing a Young index on a physical word.

The schedule is combinatorial. Dense matrices below it are numerical references,
not implementations of the conditional prefix-phase primitive.
"""

from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations, product
from math import prod

import numpy as np

from .streaming_induction import tableau_contents, tableaux, young_generator


def cells(word):
    return tuple((r, r+c) for r, c in zip(word, tableau_contents(word), strict=True))


def contents(block):
    return tuple(c-r for r, c in block)


def chunks(block, distance):
    """Split dyadically until each cell is at least the chunk length away."""
    if not block:
        return ()
    if len(block) <= min(map(distance, block)):
        return (block,)
    assert len(block) > 1
    k = len(block)//2
    return chunks(block[:k], distance)+chunks(block[k:], distance)


@dataclass(frozen=True)
class Move:
    start: int  # zero based, in the current virtual order
    a: tuple    # bottom left cells
    b: tuple    # top right cells

    @property
    def end(self):
        return self.start+len(self.a)+len(self.b)

    @property
    def gap(self):
        return min(contents(self.b))-max(contents(self.a))

    @property
    def probability(self):
        return prod(1-1/(x-y)**2 for x, y in product(contents(self.a), contents(self.b)))

    def swap(self, order):
        return order[:self.start]+order[self.start+len(self.a):self.end]+(
            order[self.start:self.start+len(self.a)]+order[self.end:])


def rectangle(start, a, b, split):
    """Adjacent exchanges of neighboring chunks in independent wavefronts."""
    if not a or not b:
        return ()
    cut = max(j for i, j in a)
    assert min(j for i, j in b) > cut
    left = chunks(a, lambda z: z[0]-split+cut-z[1])
    right = chunks(b, lambda z: split-z[0]+z[1]-cut)
    rows = [[] for _ in range(len(left)+len(right)-1)]
    base = start
    for i, x in enumerate(left):
        pos = base
        for j, y in enumerate(right):
            rows[len(left)-1-i+j].append(Move(pos, x, y))
            pos += len(y)
        base += len(x)
    return tuple(tuple(layer) for layer in rows)


def parallel(a, b):
    return tuple((a[i] if i < len(a) else ())+(b[i] if i < len(b) else ())
                 for i in range(max(len(a), len(b))))


def merge(start, a, b, low, high):
    """Stable merge by row, keeping existing column order within each row."""
    if not a or not b or low == high:
        return ()
    mid = (low+high)//2
    i = sum(r <= mid for r, c in a)
    j = sum(r <= mid for r, c in b)
    first = rectangle(start+i, a[i:], b[:j], mid)
    top = merge(start, a[:i], b[:j], low, mid)
    bottom = merge(start+i+j, a[i:], b[j:], mid+1, high)
    return first+parallel(top, bottom)


def sort_schedule(word):
    high = max(word, default=0)

    def rec(start, values):
        if len(values) < 2:
            return ()
        k = len(values)//2
        first = parallel(rec(start, values[:k]), rec(start+k, values[k:]))
        return first+merge(start, tuple(sorted(values[:k])), tuple(sorted(values[k:])), 1, high)

    return rec(0, cells(word))


@lru_cache(None)
def cut(shape, start, length, target):
    return np.diag([int(sum(tableau_contents(w)[start:start+length]) == target)
                    for w in tableaux(shape)])


def exchange(shape, move):
    """Actual representation of the stable block permutation, for comparison."""
    m, a, b = move.start, len(move.a), len(move.b)
    op = np.eye(len(tableaux(shape)))
    for j in range(b):
        for i in reversed(range(a)):
            op = young_generator(shape, m+i+j+1) @ op
    return op


def sign_of_sum(p, q):
    val, v = np.linalg.eigh(p+q-np.eye(len(p)))
    return (v*np.where(val >= 0, 1, -1)) @ v.T


def local_reset(shape, move):
    g = exchange(shape, move)
    p = cut(shape, move.start, len(move.a), sum(contents(move.a)))
    q = cut(shape, move.start, len(move.b), sum(contents(move.b)))
    return g @ sign_of_sum(p, g.T @ q @ g)


def words_and_generators(content):
    words = tuple(sorted(set(permutations(content))))
    index = {w: i for i, w in enumerate(words)}
    ops = []
    for j in range(len(content)-1):
        g = np.zeros((len(words),)*2)
        for i, w in enumerate(words):
            x, y = w[j:j+2]
            v = w[:j]+(y, x)+w[j+2:]
            g[index[v], i] = -1 if x == y < 0 else 1
        ops.append(g)
    return words, tuple(ops)


def pair_sum(generators, positions):
    """Central element of the subgroup on positions, using physical generators."""
    z = np.zeros_like(generators[0])
    for j, y in enumerate(positions):
        for x in positions[:j]:
            swap = generators[x]
            for k in range(x+1, y):
                swap = generators[k] @ swap @ generators[k]
            z += swap
    return z


def difference_projector(generators, before, additional, target):
    total = pair_sum(generators, sorted(before+additional))
    old = pair_sum(generators, sorted(before))
    val, vec = np.linalg.eigh(total-old)
    good = vec[:, abs(val-target) < 1e-7]
    return good @ good.T


def physical_reset(word, generators):
    """Return a reset acting entirely by subsets of original wires, then one permutation."""
    n = len(word)
    order = tuple(range(n))
    original = cells(word)
    u = np.eye(len(generators[0]))
    for layer in sort_schedule(word):
        for move in layer:
            mid = move.start+len(move.a)
            pre = order[:move.start]
            p = difference_projector(generators, pre, order[move.start:mid], sum(contents(move.a)))
            q = difference_projector(generators, pre, order[mid:move.end], sum(contents(move.b)))
            u = sign_of_sum(p, q) @ u
            order = move.swap(order)
    assert tuple(original[j] for j in order) == tuple(sorted(original))
    wires = list(range(n))
    for j, name in enumerate(order):
        for i in reversed(range(j, wires.index(name))):
            wires[i], wires[i+1] = wires[i+1], wires[i]
            u = generators[i] @ u
    return u
