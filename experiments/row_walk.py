"""Spectral reference for the collective row walk.

The sector probabilities are exact rational numbers. The final clipping
and angle calculations use floating point only for small checks.
"""

from fractions import Fraction
from math import asin, ceil, comb, fsum, pi, prod, sqrt


def eigenvalue(d, w, r):
    """Value of sum_j R_j F_j on base sector r."""
    return r*(2*w-d+r)


def rising(x, k):
    return prod(range(x, x+k))


def law(d, w, k=0):
    """Return q_{k,r} in order of increasing r, including zeros."""
    if not 0 <= k <= d < w:
        raise ValueError("expected 0 <= k <= d < w")
    a = 2*w-d
    return [Fraction(0)]*k + [
        Fraction(
            comb(d-k, r-k)*(a+2*r)*rising(w+k, r-k)*rising(w-d+r+1, d-r),
            rising(a+r+k, d+1-k),
        ) for r in range(k, d+1)
    ]


def fidelity(d, w, k):
    """Optimal coherent overlap in the row algebra."""
    return fsum(sqrt(p*q) for p, q in zip(law(d, w), law(d, w, k), strict=True))


def clipped_transfer(d, w, k, cap):
    """Return clipped success probability and normalized vector error."""
    start = law(d, w)
    target = law(d, w, k)
    amplitudes = [min(sqrt(x), sqrt(y)/cap) for x, y in zip(start, target, strict=True)]
    success = fsum(a*a for a in amplitudes)
    error = sqrt(fsum((a/sqrt(success)-sqrt(y))**2
                      for a, y in zip(amplitudes, target, strict=True)))
    return success, error


def squared_link(d, w, k, r):
    """Squared singular value for a normalized exterior link."""
    if not 0 <= k <= r <= d < w or k == d:
        raise ValueError("invalid link")
    return Fraction(eigenvalue(d, w, r)-eigenvalue(d, w, k), (d-k)*(2*w+k))


def schedule(d, w, target):
    """Fixed amplification rounds at each link, for all r >= target."""
    return [ceil(pi/(4*asin(sqrt(squared_link(d, w, k, target))))-0.5)
            for k in range(target)]
