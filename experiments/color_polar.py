"""Finite grouped-path maps for the paired LR polar construction.

The columns below enumerate an induced module. This is a check on the
underlying intertwiners, not an efficient way to implement them.
"""

from itertools import product
from math import prod, sqrt

import numpy as np

from .color_kernel import paths
from .streaming_induction import add_row, added_row


def stairs(k, t):
    return tuple(j*t for j in range(k, 0, -1) for _ in range(t))


def grouped(start, end, bands):
    """Select paths whose new boxes visit the given row bands in order."""
    names = {row: i for i, band in enumerate(bands) for row in band}
    basis = paths(start, end)
    out = []
    for i, path in enumerate(basis):
        word = [names[added_row(a, b)] for a, b in zip(path, path[1:])]
        if word == sorted(word):
            out.append(i)
    return np.eye(len(basis))[:, out]


def polar(matrix, tol=1.e-10):
    """Partial isometry, taking zero on the kernel."""
    u, s, vt = np.linalg.svd(matrix, full_matrices=False)
    return u[:, s > tol] @ vt[s > tol]


def _blocks(k, t):
    for i in range(k):
        yield [(j, (k-1-2*i)*t + col-row)
               for j, (row, col) in enumerate(product(range(t), repeat=2))]


def reversal(k, t):
    blocks = list(_blocks(k, t))
    return prod(sqrt(1-(x-y)**-2) for i, a in enumerate(blocks)
                for b in blocks[i+1:] for _, x in a for _, y in b)


def channel(t, distance, shape):
    """Unnormalized two-square Gram eigenvalue on one LR constituent."""
    gap = 2*distance*t
    return (prod(gap+i-j for i, w in enumerate(shape)
                 for j in range(w) if i >= t or j >= t)
            / prod(gap+i-j for i in range(t) for j in range(t)))


def pairs(k):
    """Exchange the two halves after independently reversing each one."""
    mid = k//2
    for start, stop in [(0, mid), (mid, k)]:
        for j in range(start+1, stop):
            for i in range(start, j):
                yield i, j
    for j in reversed(range(mid, k)):
        for i in range(mid):
            yield i, j


def singleton_gram(k):
    """Normalized product directly on the balanced LR space at t=1."""
    from .color_kernel import action, dim
    beta = (2,)*(k//2)
    out = np.eye(dim(beta))
    for i, j in pairs(k):
        g = list(range(k))
        g[i], g[j] = j, i
        gap = 2*(j-i)
        out = (gap*out - action((), beta, tuple(g)) @ out)/(gap+1)
    return out


def charts(k, t):
    """Two induced maps into the same skew basis, using the same cosets.

    Expand each adjacent Young generator once in two-sparse form.
    Generate all target shuffles in a tree from the grouped shuffle.
    """
    start, end = stairs(k-1, t), stairs(k, t)
    basis = paths(start, end)
    pos = {p: i for i, p in enumerate(basis)}
    colors = [tuple((added_row(x, y)-1)//t for x, y in zip(p, p[1:])) for p in basis]
    s = t*t
    top = tuple(i//s for i in range(k*s))
    seeds = [i for i, w in enumerate(colors) if w == top]
    reverse = []
    for i in seeds:
        p = basis[i]
        rows = [added_row(a, b) for a, b in zip(p, p[1:])]
        q = [start]
        for j in reversed(range(k)):
            for r in rows[j*s:(j+1)*s]:
                q.append(add_row(q[-1], r))
        reverse.append(pos[tuple(q)])
    gens = []
    for r in range(k*s-1):
        diag, partner = [], []
        for p in basis:
            x, y, z = p[r:r+3]
            u, v = added_row(x, y), added_row(y, z)
            d = z[v-1]-v-y[u-1]+u
            diag.append(1/d)
            other = p[:r+1]+(add_row(x, v),)+p[r+2:] if abs(d) > 1 else p
            partner.append(pos[other])
        a = np.array(diag)[:, None]
        gens.append((a, np.sqrt(1-a**2), partner))

    def step(x, r):
        a, b, swap = gens[r]
        return a*x + b*x[swap]

    def traverse(indices, root):
        seen = {root: np.eye(len(basis))[:, indices]}
        queue = [root]
        for w in queue:
            for r, (a, b) in enumerate(zip(w, w[1:])):
                if a == b:
                    continue
                v = w[:r]+(b, a)+w[r+2:]
                if v not in seen:
                    seen[v] = step(seen[w], r)
                    queue.append(v)
        return np.hstack([seen[w] for w in sorted(seen)])

    return traverse(seeds, top), traverse(reverse, top[::-1])
