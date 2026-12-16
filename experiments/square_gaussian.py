"""Small witnesses and a rank certificate for the whole-square determinant test.

The open sweep starts with the actual old edge data. The independent
prediction uses the singleton transform, complement and a forced frame.
Run with python -m experiments.square_gaussian.
"""

from collections import defaultdict
from itertools import combinations, permutations
from math import comb

import numpy as np

if __package__:
    from .double_pieri import cell, grid_column
else:
    from double_pieri import cell, grid_column


def col_singleton(perm):
    """One matching, with letter i sent to column perm[i]."""
    r = len(perm)
    tab = tuple(tuple(int(v == j) for j in range(r)) for v in perm)
    return grid_column(tab, ((1, -1),)*r, ((1, 1),)*r)


def col_framed(perm, p, *, target=None, first=False):
    """Dense core of holes perm, p special runs per axis, old endpoints p by p."""
    r = len(perm)
    tab = tuple(tuple(int(v != j) for j in range(r)) for v in perm)
    return col_core(tab, p, target=target, first=first)


def col_core(tab, p, *, target=None, first=False):
    """Arbitrary binary square inside a full special frame."""
    r = len(tab)
    t = r+p
    # The left path, read from the old central corner out to the SW.
    def count(b):
        return min(b, p) if first else max(0, b-r)

    old_v = tuple((count(i),)*p if count(i) else () for i in range(t+1))
    states = {(old_v, ()): 1.}
    for j in range(t):
        old_h = (p,)*count(j+1)
        fronts = {(v, (old_h,), h): x for (v, h), x in states.items()}
        for i in range(t):
            a, b = (i-p, j-p) if first else (i, j)
            special = not (0 <= a < r and 0 <= b < r)
            hit = int(special or tab[a][b])
            out = defaultdict(float)
            for (v, cut, h), x in fronts.items():
                moves = cell(v[0], v[1], cut[-1], hit, -1, 1)
                if special:
                    assert len(moves) == 1
                for new, y in moves:
                    if target is not None:
                        if i == t-1 and new != target[1][j]:
                            continue
                        if j == t-1 and new != target[0][i]:
                            continue
                    out[v[1:], cut+(new,), h] += x*y
            fronts = out
        states = {(cut, h+(cut[-1],)): x for (_, cut, h), x in fronts.items()}
    return {(v[1:], h): x for (v, h), x in states.items()}


def _transpose(shape):
    return tuple(sum(a > j for a in shape) for j in range(max(shape, default=0)))


def _complement(shape, w, h):
    return tuple(w-a for a in reversed(shape+(0,)*(h-len(shape))) if a < w)


def complement_sign(margins, q, shape):
    """Exact signed Hodge twist, with the star last."""
    exponent = len(margins)*comb(q, 2)
    exponent += sum(m*(q+1)-comb(m+1, 2) for m in margins)
    exponent += sum(a*x for a, x in enumerate(shape, 1))
    return (-1)**exponent


def frame_sign(r, p, mass=None):
    """The extra parity vanishes for permutation holes since r(r-1) is even."""
    t = r+p
    return (-1)**(p*p*t + p*comb(t, 2) + r*comb(p, 2) + p*(mass or 0))


def complement_and_frame(pair, p, *, first=False):
    """Predict the two outgoing chains from one singleton pair."""
    v, h = pair
    r = len(v)
    a = tuple(_complement(s, i, r) for i, s in enumerate(v, 1))
    b = tuple(_complement(s, r, j) for j, s in enumerate(h, 1))
    assert a[-1] == b[-1]

    def corner(i, j):
        base = _transpose((p+r,)*i + _transpose(a[-1]))
        return (p+r+i,)*j + base

    east = tuple((p+i,)*p+s for i, s in enumerate(a, 1))
    south = tuple(_transpose((p+j,)*p+_transpose(s)) for j, s in enumerate(b, 1))
    if first:
        width = 2*p+r
        head = tuple((width,)*i+(p,)*p for i in range(1, p+1))
        return (tuple(_transpose(s) for s in head) +
                tuple(_transpose((width,)*p+_transpose(s)) for s in east),
                head + tuple((width,)*p+s for s in south))
    return (east + tuple(corner(i, p) for i in range(1, p+1)),
            south + tuple(corner(p, j) for j in range(1, p+1)))


def triple_chain(k):
    """Fill a three-row rectangle by columns."""
    return tuple(tuple(q+int(i < j) for i in range(3) if q or i < j)
                 for q in range(k) for j in range(1, 4))


def triple_permutation(sigma, tau):
    return tuple(3*dest+i for a, b in zip(sigma, tau, strict=True)
                 for i, dest in enumerate((a, b, b)))


def cycle_count(sigma, tau):
    rel = dict(zip(sigma, tau, strict=True))
    cycles = 0
    while rel:
        x = next(iter(rel))
        while x in rel:
            x = rel.pop(x)
        cycles += 1
    return cycles


def laplace_certificate(k):
    """Return numerator and denominator of the squared determinant-count bound."""
    return 81**k, comb(k+80, 80)*comb(3*k, k)**2


def split_permutation_state(r, b, phases):
    """Normalized exterior split into b and r-b holes for an arbitrary phase gauge."""
    labels = tuple(permutations(range(r)))
    if len(phases) != len(labels):
        raise ValueError("need one phase per permutation")
    entries = {}
    left, right = {}, {}
    for pi, phase in zip(labels, phases, strict=True):
        for group in combinations(range(r), b):
            x = tuple((i, pi[i]) for i in group)
            y = tuple((i, pi[i]) for i in range(r) if i not in group)
            sign = (-1)**(sum(group)-b*(b-1)//2)
            entries[left.setdefault(x, len(left)), right.setdefault(y, len(right))] = sign*phase
    a = np.zeros((len(left), len(right)), dtype=complex)
    for ij, amp in entries.items():
        a[ij] = amp
    return a / np.linalg.norm(a)


if __name__ == "__main__":
    for k in (1, 2, 3):
        chain = triple_chain(k)
        ref = complement_and_frame((chain, chain), 3*k)
        identity = tuple(range(3*k))
        norm = abs(col_framed(identity, 3*k, target=ref)[ref])
        for tau in permutations(range(k)):
            sigma = tuple(range(k))
            stated = 3.**(cycle_count(sigma, tau)-k)
            pi = triple_permutation(sigma, tau)
            observed = abs(col_framed(pi, 3*k, target=ref)[ref])/norm
            print(f"k={k}, tau={tau}, predicted {stated:.9g}, observed {observed:.9g}")
    for k in (336, 337, 500, 1000):
        a, b = laplace_certificate(k)
        print(f"k={k}, squared term count >= {a/b:.9g}")
