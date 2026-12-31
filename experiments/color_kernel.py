"""Finite two-sided transform via one skew block swap per color.

This reference uses no open growth cells. Dense contractions test
identities only and are not gate counts.
"""

from functools import lru_cache
from itertools import product
from math import factorial, prod, sqrt

import numpy as np

from .joint_seed import _reversed
from .pieri_stream import transpose
from .streaming_induction import add_row, added_row, removable_rows, remove_row


@lru_cache(maxsize=None)
def dim(shape):
    dual = transpose(shape)
    return factorial(sum(shape)) // prod(
        width-j+dual[j]-i-1 for i, width in enumerate(shape) for j in range(width)
    )


@lru_cache(maxsize=512)
def paths(start, end):
    if start == end:
        return ((start,),)
    padded = start+(0,)*len(end)
    return tuple(path+(end,) for row in removable_rows(end)
                 if end[row-1] > padded[row-1]
                 for path in paths(start, remove_row(end, row)))


@lru_cache(maxsize=512)
def lower(shape, count):
    if not count:
        return (shape,)
    return tuple(sorted({remove_row(s, i) for s in lower(shape, count-1)
                         for i in removable_rows(s)}))


@lru_cache(maxsize=512)
def action(start, end, permutation):
    """Young action. The permutation sends old slots to new ones."""
    basis = paths(start, end)
    assert len(permutation) == sum(end)-sum(start)
    pos = {p: j for j, p in enumerate(basis)}
    result = np.eye(len(basis))
    order = list(permutation)
    for i in range(len(order)):
        j = order.index(i)
        for r in reversed(range(i, j)):
            order[r:r+2] = order[r:r+2][::-1]
            before = result.copy()
            for a, path in enumerate(basis):
                x, y, z = path[r:r+3]
                u, v = added_row(x, y), added_row(y, z)
                dist = (z[v-1]-v)-(y[u-1]-u)
                result[:, a] = before[:, a]/dist
                if abs(dist) > 1:
                    other = path[:r+1]+(add_row(x, v),)+path[r+2:]
                    result[:, a] += sqrt(1-dist**-2)*before[:, pos[other]]
    # Sorting right-multiplies by the inverse of the requested element.
    return result.T


def priority(color):
    """The first pass is zero. Current hits follow all survivors."""
    return (0, color) if color % 2 else (1, -color)


def canonical(hist):
    return tuple(c for c in sorted(range(len(hist)), key=priority) for _ in range(hist[c]))


@lru_cache(maxsize=512)
def kernel(theta, peak, hist):
    """Unscaled identity-matching amplitudes, one matrix per histogram."""
    n, m = sum(theta), sum(hist)
    assert len(hist) == 1+len(set(theta)) and sum(peak) == n+m
    basis = paths(theta, peak)
    out = np.zeros((len(basis),)*2)
    s = m-hist[0]
    if not s:
        return np.eye(len(basis))*sqrt(dim(peak)*factorial(n)/(dim(theta)*factorial(n+m)))
    if s > n:
        return out
    width, height = theta[0], len(theta)
    for valley in lower(theta, s):
        small = paths(valley, theta)
        turned = tuple(_reversed(p, width, height) for p in small)
        child_start, child_end = turned[0][0], turned[0][-1]
        indices = [paths(child_start, child_end).index(p) for p in turned]
        child = kernel(child_start, child_end, hist[1:])[np.ix_(indices, indices)]
        factor = sqrt(dim(peak)*dim(valley)*factorial(n)**2 /
                      (dim(theta)**2*factorial(n-s)*factorial(n+m)))
        swap = tuple(range(s, 2*s))+tuple(range(s))
        for i, v in enumerate(basis):
            for j, h in enumerate(basis):
                if v[s:] != h[s:]:
                    continue
                joined = paths(valley, v[s])
                left = [joined.index(c+v[1:s+1]) for c in small]
                right = [joined.index(a+h[1:s+1]) for a in small]
                block = action(valley, v[s], swap)[np.ix_(left, right)]
                out[i, j] += factor*np.sum(block*child.T)
    return out


def identity_section(theta, peak):
    """Transport by conjugation from canonical words and stack by color."""
    m = sum(peak)-sum(theta)
    colors = range(1+len(set(theta)))
    sections = {}
    for word in product(colors, repeat=m):
        hist = tuple(word.count(c) for c in colors)
        order = tuple(sorted(range(m), key=lambda i: priority(word[i])))
        assert tuple(word[i] for i in order) == canonical(hist)
        u = action(theta, peak, order)
        sections[word] = u @ kernel(theta, peak, hist) @ u.T
    return sections


def unpack(theta, peak, rows):
    """Full transform columns for one peak, including both carrier indices."""
    section = identity_section(theta, peak)
    columns = []
    for row in rows:
        dest, colors = zip(*row, strict=True)
        # Rows record H partner by V slot, i.e. pi^{-1}. Move H only.
        columns.append((section[colors] @ action(theta, peak, dest).T).ravel())
    return np.array(columns)
