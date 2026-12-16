"""Small models of a phase-insensitive half-set read at bounded point degree.

The LR calculation uses ballot fillings. The independent coset projector uses
the full Fourier matrix. Binary-slice transforms use the local Pieri stream.
"""
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, permutations
from math import comb, sqrt

import numpy as np

if __package__:
    from .pieri_stream import bases, streamed
    from .plancherel_path import dim, shapes
    from .seed_both import reference
    from .streaming_induction import fourier_basis
    from .young_subgroup_extension import lr_count
else:
    from pieri_stream import bases, streamed
    from plancherel_path import dim, shapes
    from seed_both import reference
    from streaming_induction import fourier_basis
    from young_subgroup_extension import lr_count


@lru_cache(maxsize=2048)
def induced(a, b):
    """Restriction-weighted law of the two-block type (a,b)."""
    n = sum(a) + sum(b)
    denom = comb(n, sum(a)) * dim(a) * dim(b)
    return tuple((s, Fraction(c * dim(s), denom)) for s in shapes(n)
                 if (c := lr_count(a, b, s)))


def spectrum(m, t, transpose=True):
    """Eigenvalue of the compressed shape test on each stabilizer type."""
    k = 2*m - t
    return {(a, b): sum((p for s, p in induced(a, b)
                         if s[0] >= k or (transpose and len(s) >= k)), Fraction(0))
            for a in shapes(m) for b in shapes(m)}


def predicted(m, t, transpose=True):
    if t >= m - int(transpose):
        return Fraction(1)
    return Fraction(comb(2*m, t), comb(2*m, m))


def sorting_sign(g, subset):
    points = [g.index(a) for a in subset]
    return (-1)**sum(x > y for i, x in enumerate(points) for y in points[i+1:])


def coset_matrix(m, t, transpose=True):
    """Restrict the full Young support projector to h^{-1}E=E."""
    n = 2*m
    e = tuple(range(1, n, 2))
    group = tuple(permutations(range(n)))
    ids = [i for i, g in enumerate(group) if all(g[x] in e for x in e)]
    keep = [i for i, (s, _, _) in enumerate(fourier_basis(n))
            if s[0] >= n-t or (transpose and len(s) >= n-t)]
    a = reference(n)[np.ix_(keep, ids)]
    signs = np.array([[sorting_sign(group[i], subset) for subset in (e, tuple(range(0,n,2)))]
                      for i in ids])/sqrt(len(ids))
    return a.conj().T @ a, signs


@lru_cache(maxsize=64)
def slice_frame(n, k):
    """Rows are shape and Young index. Columns are increasing k-subsets."""
    incoming, outgoing = bases((n-k,), k, 1)
    return (tuple(tuple(i-1 for i in x) for x, _ in incoming), tuple(outgoing),
            streamed((n-k,), k, 1))


def hazards(n, t):
    """Reverse sequential preparation of the second-row amplitudes."""
    remaining = 1.
    p = np.zeros(t+1)
    for j in range(t, -1, -1):
        keep = j/(n-j+1)
        p[j] = remaining * (1-keep)
        remaining *= keep
    return np.sqrt(p)


def truncated_read(g, t):
    """One hidden t-subset action between small-alphabet changes of basis."""
    n = len(g)
    m = n//2
    assert n == 2*m and 0 <= t <= m
    large, labels, a = slice_frame(n, m)
    small, rows, b = slice_frame(n, t)
    ids = [labels.index(x) for x in rows]
    e = tuple(range(1,n,2))
    wanted = tuple(x for x in range(n) if g[x] in e)
    anchor = a[ids, large.index(e)]
    anchor = anchor/np.linalg.norm(anchor)
    start = b.T @ anchor
    # Oracle evaluates the simultaneous preimage of all occupied positions.
    finish = np.empty_like(start)
    for j, x in enumerate(small):
        result = tuple(i for i in range(n) if g[i] in x)
        finish[small.index(result)] = start[j]
    read = a[ids].T @ (b @ finish)
    return read, large.index(wanted), a[ids].T @ a[ids]


def adjacent_weight(n, j):
    """Coefficient from level j-1 to level j on the balanced slice."""
    if j == 0 or j == n//2+1:
        return 0.
    r = n-2*j+2
    return sqrt(r*r*j*(n-j+2)/(n*n*(r*r-1)))


def invariant_lines(n):
    """Columns are normalized projections of the public subset."""
    sets, labels, a = slice_frame(n,n//2)
    e = tuple(range(1,n,2))
    vectors = []
    for j in range(n//2+1):
        b = a[[i for i,(s,_) in enumerate(labels) if s[0] == n-j]]
        v = b.T @ b[:,sets.index(e)]
        vectors.append(v/np.linalg.norm(v))
    points = np.array([[1 if i in y else -1 for i in range(n)] for y in sets])
    return points * points[sets.index(e)], np.array(vectors).T
