"""Finite checks of the padded vacuum observable in Fourier coordinates.

Use exact path counts for the suffix law, and the independent direct Fourier
matrix for coherent compressions. Group enumeration here is only a verifier.
"""
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import permutations
from math import comb, factorial

import numpy as np

if __package__:
    from .plancherel_path import addable, dim
    from .seed_both import reference
    from .streaming_induction import fourier_basis
else:
    from plancherel_path import addable, dim
    from seed_both import reference
    from streaming_induction import fourier_basis


def rectify(inner, suffix):
    """Slide holes from the bottom inner row up. Return the straight row word."""
    cells = {cell: label for label, cell in enumerate(suffix, 1)}
    for i in reversed(range(len(inner))):
        for j in reversed(range(inner[i])):
            hole = (i, j)
            while True:
                a, b = hole
                neighbors = [pos for pos in ((a+1, b), (a, b+1)) if pos in cells]
                if not neighbors:
                    break
                child = min(neighbors, key=cells.get)
                cells[hole] = cells.pop(child)
                hole = child
    return tuple(i+1 for (i, _), _label in sorted(cells.items(), key=lambda x: x[1]))


def rectified_law(inner, r):
    """Exact joint distribution of final shape and rectified suffix tableau."""
    law = defaultdict(Fraction)
    denom = dim(inner) * factorial(sum(inner)+r) // factorial(sum(inner))

    def visit(shape, suffix):
        if len(suffix) == r:
            law[shape, rectify(inner, suffix)] += Fraction(dim(shape), denom)
            return
        for child in addable(shape).values():
            i = next(i for i, w in enumerate(child) if i >= len(shape) or shape[i] != w)
            visit(child, suffix+((i, child[i]-1),))

    visit(inner, ())
    return dict(law)


def hits(g):
    return sum(a % 2 == b % 2 == 1 for a, b in zip(g[::2], g[1::2], strict=True))


def pad(r, j):
    if r % 2 or not 0 <= j <= r//4:
        raise ValueError("impossible padding")
    p = list(range(r))
    for a in range(0, 4*j, 4):
        p[a+1], p[a+2] = p[a+2], p[a+1]
    return tuple(p)


def level_size(n, t):
    """Cardinality of the hidden level with t full pairs."""
    k = n//2
    if n % 2 or not 0 <= t <= k//2:
        return 0
    return comb(k, t)*comb(k-t, t)*2**(k-2*t)*factorial(k)**2


def noise_constant(n, r, j):
    """Exact trace-to-compressed-operator constant and a maximizing level."""
    if n % 2 or r % 2 or not 0 <= j <= r//4:
        raise ValueError("impossible padding")
    return max((Fraction(level_size(n, t), level_size(n+r, t+j)), t)
               for t in range(n//4+1))


@lru_cache(maxsize=None)
def fourier(n):
    return reference(n).real


def embedding(n, p):
    """Return Fourier matrix of h -> h + p and its ambient column indices."""
    lookup = {g: i for i, g in enumerate(permutations(range(n+len(p))))}
    indices = [lookup[h+tuple(n+x for x in p)] for h in permutations(range(n))]
    return fourier(n+len(p))[:, indices] @ fourier(n).T, indices


def rectified_masks(n, r, word):
    """Two diagonal projectors, each fixing a particular rectified suffix."""
    @lru_cache(maxsize=None)
    def match(path):
        rows = [0]*(n+r)
        for row in path[:n]:
            rows[row-1] += 1
        inner = tuple(w for w in rows if w)
        cells = []
        for row in path[n:]:
            cells.append((row-1, rows[row-1]))
            rows[row-1] += 1
        return rectify(inner, cells) == word

    return tuple(np.array([match(rec[i]) for rec in fourier_basis(n+r)])
                 for i in (1, 2))


def wide_witness(n, r, j):
    """Compute the hidden column errors and action on the old trivial vector."""
    ambient = fourier(n+r)
    v, _ = embedding(n, pad(r, j))
    good = np.array([nu[0] < n for nu, _, _ in fourier_basis(n+r)])
    sign = np.array([(-1)**hits(g) for g in permutations(range(n+r))])
    ideal = (ambient*sign) @ ambient.T
    damaged = good[:, None] * ideal * good
    col_errors = np.linalg.norm((damaged-ideal) @ ambient, axis=0)
    trivial = fourier(n).sum(axis=1) / np.sqrt(factorial(n))
    compressed = tuple(v.T @ (a @ (v @ trivial)) for a in (ideal, damaged))
    return (~good).mean(), col_errors, compressed


def padded_split(n, m):
    """Coefficients of the split after embedding, in hidden coordinates."""
    group = list(permutations(range(m)))
    ids = {g: i for i, g in enumerate(group)}
    split = np.zeros((len(group), len(group), factorial(n)))
    for i, h in enumerate(permutations(range(n))):
        g = h+tuple(range(n, m))
        for y, p in enumerate(group):
            x = ids[tuple(g[a] for a in p)]
            split[x, y, i] = 1/np.sqrt(len(group))
    return split


def report_character(split, report):
    """Each report column indexes a guessed permutation with no other work."""
    mfac = split.shape[0]
    m = next(t for t in range(1, mfac+1) if factorial(t) == mfac)
    group = list(permutations(range(m)))
    signs = np.array([[(-1)**x[y.index(0)] for y in group] for x in group])
    tape = np.einsum('ax,by,xyi->abi', report, report, split, optimize=True)
    return np.einsum('abi,ab,abj->ij', tape.conj(), signs, tape, optimize=True)
