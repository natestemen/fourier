"""Dense test of simultaneous biased seeds on both sides of a group QFT.

On a small consecutive subgroup the coherent extraction/seed/reinsertion
maps are matrix units d/|G| sum_g rho(g)[seed,i] U(g). We evaluate them
on permutations before the signed grid and independently on the two
Young tableau factors after it. The sum over all saved labels implements
the full transform. This verifier intentionally enumerates small groups.
"""
from functools import lru_cache
from itertools import permutations
from math import factorial

import numpy as np

if __package__:
    from .pieri_stream import transpose
    from .streaming_induction import (
        direct_fourier_matrix, partitions, tableaux, transversal_words, young_transversal,
    )
    from .strip_lift import digits, representation
else:
    from pieri_stream import transpose
    from streaming_induction import (
        direct_fourier_matrix, partitions, tableaux, transversal_words, young_transversal,
    )
    from strip_lift import digits, representation


def biased_seed(shape, cutoff, right=False):
    """Long rows then remaining columns; transpose the recipe on the right."""
    if cutoff < 0:
        raise ValueError("negative cutoff")
    outer = transpose(shape) if right else shape
    d = sum(w > cutoff for w in outer)
    rows = tuple((i, j) for i, w in enumerate(outer[:d], 1) for j in range(1, w+1))
    heights = tuple(w-d for w in transpose(outer) if w > d)
    cols = tuple((i, j) for j, h in enumerate(heights, 1) for i in range(d+1, d+h+1))
    sign = -1 if right else 1
    runs = tuple((w, sign) for w in outer[:d]) + tuple((h, -sign) for h in heights)
    return runs, tuple(j if right else i for i, j in rows+cols)


@lru_cache(maxsize=None)
def _group(n):
    return tuple(permutations(range(1, n+1)))


def _actions(n, start, size, right):
    """Return the same small group acting on input and Fourier output."""
    N = factorial(n)
    source = np.zeros((factorial(size), N, N))
    target = np.zeros_like(source)
    pos = {p: i for i, p in enumerate(_group(n))}
    for j, perm in enumerate(_group(size)):
        g = list(range(1, n+1))
        g[start:start+size] = [start+t for t in perm]
        inv = np.argsort(g)
        for i, p in enumerate(_group(n)):
            # L(g)|p> = |g p>, R(g)|p> = |p g^{-1}>.
            key = tuple(p[k] for k in inv) if right else tuple(g[t-1] for t in p)
            source[j, pos[key], i] = 1
        offset = 0
        for part in partitions(n):
            shape = tuple(part)
            d = len(tableaux(shape))
            a = np.eye(d)
            for k, rank in enumerate(digits(perm), 1):
                a = young_transversal(shape, start+k, start+rank) @ a
            b = np.kron(np.eye(d), a) if right else np.kron(a, np.eye(d))
            target[j, offset:offset+d*d, offset:offset+d*d] = b
            offset += d*d
    return source, target


def _units(n, start, size, right, cutoff):
    source, target = _actions(n, start, size, right)
    for part in partitions(size):
        shape = tuple(part)
        runs, word = biased_seed(shape, cutoff, right)
        t = tableaux(shape).index(word)
        d = len(tableaux(shape))
        # The output matrix unit [i,t] is the transpose of [t,i].
        coeff = np.array([representation(shape, g)[t] for g in _group(size)])
        weights = (d / factorial(size))*coeff.T
        before = np.einsum('ig,gab->iab', weights, source)
        after = np.einsum('ig,gba->iab', weights, target)
        for a, b in zip(before, after):
            yield runs, a, b


def _side(n, blocks, right, cutoff):
    if any(m <= 0 for m in blocks) or sum(blocks) != n:
        raise ValueError("blocks must be a composition of n")
    eye = np.eye(factorial(n))
    entries = [((), eye, eye)]
    start = 0
    for size in blocks:
        if size == 1:
            entries = [(runs+((1, -1 if right else 1),), a, b) for runs, a, b in entries]
        else:
            units = list(_units(n, start, size, right, cutoff))
            entries = [(runs+tail, c @ a, b @ d) for runs, a, b in entries
                       for tail, c, d in units]
        start += size
    return entries


def both_sides(n, left_blocks, right_blocks, cutoff=1, *, transform=None):
    """Return all columns and the maximum saved-label seed leakage.

    Inputs use lexicographically ordered one-line permutations, and
    outputs follow streaming_induction.fourier_basis. Labels with the
    same prescribed signs can share a grid. They still have separate
    matrix units and must be restored coherently.
    """
    if transform is None:
        if __package__:
            from .double_pieri import signed_transform as transform
        else:
            from double_pieri import signed_transform as transform

    left = _side(n, left_blocks, False, cutoff)
    right = _side(n, right_blocks, True, cutoff)
    result = np.zeros((factorial(n),)*2)
    leak = 0.
    grids = {}
    for l, a, b in left:
        for r, c, d in right:
            if (l, r) not in grids:
                grids[l, r] = transform(l, r)
            p, q, grid = grids[l, r]
            encoded = a @ c
            source = p.T @ encoded
            leak = max(leak, np.linalg.norm(encoded - p @ source))
            transformed = q @ (grid @ source)
            restored = b @ d @ transformed
            leak = max(leak, np.linalg.norm(transformed - d.T @ b.T @ restored))
            result += restored
    return result, leak


def reference(n):
    """Independently reorder the direct matrix from insertion-digit order."""
    col = {w: i for i, w in enumerate(transversal_words(n))}
    return direct_fourier_matrix(n)[:, [col[digits(p)] for p in _group(n)]]
