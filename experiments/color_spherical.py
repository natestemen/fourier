"""Exact probabilities of the one-plateau, one-fresh-coordinate transfer.

The compact quantum preparation uses log-binomial arithmetic. These rational
functions provide independent reference values without simulating a circuit.
"""

from fractions import Fraction
from math import comb, prod, sqrt


def radial_probability(p, d, u, total):
    """Distribution of the total number of transfers on channel u."""
    if not (p >= 1 and 0 <= u <= d):
        raise ValueError("inadmissible spherical channel")
    if not 0 <= total <= u:
        return Fraction(0)
    return Fraction(comb(d-total, u-total)*comb(u+p+total-1, total), comb(d+u+p, u))


def radial_mode(p, d, u):
    """A mode, choosing the upper one at a tie."""
    if u == 0:
        return 0
    return max(0, min(u, 1+(u*(u+p)-d)//(d+p-1)))


def suffix_cdf(length, d, total, bound):
    """Given total on length coordinates, CDF of the next suffix total."""
    if length < 1 or not 0 <= total <= d:
        raise ValueError("inadmissible suffix")
    if bound < 0:
        return Fraction(0)
    if bound >= total:
        return Fraction(1)
    return Fraction(comb(length+bound-1, bound)*comb(d+length-total-1, length-1),
                    comb(length+total-1, total)*comb(d+length-bound-1, length-1))


def count_probability(d, u, counts):
    """Factor the count law into a radial preparation and suffix splits."""
    if any(x < 0 for x in counts):
        raise ValueError("negative count")
    p = len(counts)
    left = sum(counts)
    weight = radial_probability(p, d, u, left)
    if not weight:
        return weight
    for i, r in enumerate(counts):
        a = suffix_cdf(p-i, d, left, left-r)
        b = suffix_cdf(p-i, d, left, left-r-1)
        weight *= a-b
        left -= r
    return weight


def count_amplitude(d, u, counts):
    """Signed amplitude with the divided-power convention for output labels."""
    return (-1)**sum(counts)*sqrt(count_probability(d, u, counts))


def ladder_mass(p, u, total):
    """Sum of squared norms of the factorial-scaled divided powers."""
    return comb(u, total)*prod(range(u+p, u+p+total))
