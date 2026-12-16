"""Channels and exchange parities for four copies of (r+1, r,..., r).

The shape tests are linear scans. Only inputs() and outputs() enumerate a
block. See docs/qft/marks/box-channels.md for the Ferrers graph and two-box proofs.
"""

from itertools import combinations_with_replacement, product
from math import comb
from typing import NamedTuple


class Counts(NamedTuple):
    single: int
    double: int

    @property
    def dimension(self):
        return self.single + 4*self.double


def _check(p, r):
    if p < 1 or r < 1:
        raise ValueError("p and r must both be positive")


def margin(p, r):
    _check(p, r)
    return (r+1,) + (r,)*(p-1)


def counts(p, r):
    """Number of distinct final shapes of multiplicity one and two."""
    _check(p, r)
    single = (r+2)*comb(p+r-1, p-1)
    double = comb(r+1, 2)*comb(p+r-2, p-2) if p >= 2 else 0
    return Counts(single, double)


def dimension(p, r):
    return counts(p, r).dimension


def _trim(a):
    return tuple(x for x in a if x)


def _partition(a, length):
    return (len(a) <= length and (not a or a[-1] >= 0)
            and all(x >= y for x, y in zip(a, a[1:])))


def _pad(a, length):
    return tuple(a) + (0,)*(length-len(a))


def _dual(a, r):
    return tuple(r-x for x in reversed(a))


def _inside(p, r):
    for a in combinations_with_replacement(range(r+1), p):
        yield a[::-1]


def _corners(p, r):
    yield from _inside(p, r)
    for a in _inside(p-1, r):
        yield (r+1,) + a


def _increments(a):
    return tuple(i for i in range(len(a)) if not i or a[i-1] > a[i])


def _add(a, i):
    return a[:i]+(a[i]+1,)+a[i+1:]


def couples(p, r, a, b):
    """Whether c^{rho}_{a,b}=1, including the top-row overflow."""
    _check(p, r)
    if not (_partition(a, p) and _partition(b, p)):
        return False
    diff = [x-y for x, y in zip(_pad(b, p), _dual(_pad(a, p), r), strict=True)]
    return min(diff) >= 0 and sum(diff) == 1


def neighbors(p, r, a):
    """All b with c^{rho}_{a,b}=1."""
    _check(p, r)
    if not _partition(a, p):
        return
    base = _dual(_pad(a, p), r)
    for i in _increments(base):
        b = _add(base, i)
        if b[-1] >= 0:
            yield _trim(b)


def inputs(p, r):
    """Yield (kappa, xi, eta, omega). The four input copy labels are zero."""
    _check(p, r)
    for center in _corners(p, r):
        a = _trim(center)
        for b, c in product(neighbors(p, r, a), repeat=2):
            yield a, b, c, a
            if b != c:
                yield b, a, a, c


def paths(p, r, t):
    """Possible orders of two additions, with zero-based rows.

    These count LR lines. No particular numerical orthonormal gauge is implied.
    """
    _check(p, r)
    if not _partition(t, 2*p) or sum(t) != 2*(p*r+1):
        return ()
    t = _pad(t, 2*p)
    lower = _dual(t[p:], r)
    upper = tuple(x-r for x in t[:p])
    if upper[-1] < 0 or any(a > b for a, b in zip(lower, upper, strict=True)):
        return ()
    i, j = [i for i in range(p) for _ in range(upper[i]-lower[i])]
    if i == j:
        return ((i, j),)
    if lower[j] == lower[j-1]:
        return ((i, j),)
    return ((i, j), (j, i))


def multiplicity(p, r, t):
    return len(paths(p, r, t))


def outputs(p, r):
    """Yield (T, multiplicity) once for each final shape."""
    _check(p, r)
    for lower in _inside(p, r):
        delta = _trim(_dual(lower, r))
        for i in _increments(lower):
            middle = _add(lower, i)
            for j in _increments(middle):
                if j < i:
                    continue
                upper = _add(middle, j)
                mult = 1 + int(j > i and lower[j-1] > lower[j])
                yield tuple(r+x for x in upper) + delta, mult
    # Here the dual lower weight ends in -1. Both steps must be in row p.
    for tail in _inside(p-1, r-1):
        lower = tuple(x+1 for x in tail) + (-1,)
        upper = lower[:-1] + (1,)
        yield tuple(r+x for x in upper) + _trim(_dual(lower, r)), 1


def flip_trace(p, r, t):
    """Trace of interchange on the LR multiplicity space at T."""
    _check(p, r)
    if not _partition(t, 2*p) or sum(t) != 2*(p*r+1):
        return 0
    t = _pad(t, 2*p)
    beta = [x+2*p-1-i for i, x in enumerate(t)]
    quotients = []
    for parity in (0, 1):
        coords = [x//2 for x in beta if x % 2 == parity]
        if len(coords) != p:
            return 0
        quotients.append(tuple(x-p+1+i for i, x in enumerate(coords)))
    if not couples(p, r, *quotients):
        return 0
    return (-1)**sum(t[1::2])
