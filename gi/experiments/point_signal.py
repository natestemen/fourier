"""Exact finite checks for the point-image detector target; no hidden oracle in a test.

The planted permutation is used by the reference to score a proposed readout.
The survivors are entries in a density matrix, not an available success flag.
"""

from collections import Counter
from fractions import Fraction
from itertools import permutations
from math import comb, factorial, prod


def mul(p, q):
    return tuple(p[j] for j in q)


def inv(p):
    return tuple(p.index(i) for i in range(len(p)))


def group(m):
    if type(m) is not int or not 2 <= m <= 6:
        raise ValueError("reference requires 2 <= m <= 6")
    return tuple(permutations(range(m)))


def point_counts(s, i):
    """Start from the actual active-branch action on (x,y), then read x^-1 y."""
    ps = group(len(s))
    if tuple(s) not in ps or type(i) is not int or not 0 <= i < len(s):
        raise ValueError("invalid permutation or point")
    # A different anchor for every g. Survival is independent of it.
    si = inv(s)
    counts = [Counter() for _ in s]
    for x, g in zip(reversed(ps), ps):
        y = mul(x, g)
        xx, yy = mul(y, si), mul(x, s)
        gg = mul(inv(xx), yy)
        j = g[i]
        counts[j]["rows"] += 1
        counts[j]["survive"] += gg[i] == j
        counts[j]["fixed"] += (xx, yy) == (x, y)
    return counts


def baseline_edge_law(s):
    """Read g and sign, then emit g(i) on + or a different image on -."""
    m = len(s)
    ps = group(m)
    if tuple(s) not in ps:
        raise ValueError("invalid secret")
    law = Counter()
    for i in range(m):
        for g in ps:
            plus = Fraction(1) if g == s else Fraction(1, 2)
            for j in range(m):
                law[i, j] += (plus if g[i] == j else (1-plus)/(m-1))/(m*len(ps))
    return law


def collision(law):
    return sum(v*v for v in law.values())


def pinching_fraction(m, k):
    """Fraction of hidden off-diagonals left after reading k distinct images."""
    if type(m) is not int or type(k) is not int or not 0 <= k <= m:
        raise ValueError("require integer 0 <= k <= m")
    total = Fraction(0)
    for a in range(k//2 + 1):
        for b in range(min(k-2*a, m-k) + 1):
            fixed = k-2*a-b
            total += Fraction(1, factorial(fixed)*2**a*factorial(a)*factorial(b))
    return total / comb(m, k)


def fourier_point_bias(m):
    """Exact predicted bias; the circuit does not enumerate these partitions."""
    from fourier.diagrams import partitions
    if type(m) is not int or not 2 <= m <= 40:
        raise ValueError("finite hook-length check requires 2 <= m <= 40")
    order = factorial(m-1)
    def degree(shape):
        return order // prod(row-j+sum(other>j for other in shape[i+1:])
                             for i,row in enumerate(shape) for j in range(row))
    return Fraction(sum(degree(shape)**3 for shape in partitions(m-1)), 2*m*order**2)


def twirled_law(s, sampler):
    """Exhaust the two endpoint relabelings for an arbitrary conditional edge law."""
    m = len(s)
    if m > 4:
        raise ValueError("explicit two-sided twirl requires m <= 4")
    ps = group(m)
    if tuple(s) not in ps:
        raise ValueError("invalid secret")
    out = Counter()
    for u in ps:
        for v in ps:
            ui, vi = inv(u), inv(v)
            new = mul(mul(u, s), vi)
            for (i, j), mass in sampler[new].items():
                out[vi[i], ui[j]] += Fraction(mass, len(ps)**2)
    return out
