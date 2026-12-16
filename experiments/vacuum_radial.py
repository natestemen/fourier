"""Check the vacuum double-coset transform and Johnson conditional law.

Only the routines involving a slice frame use dense matrices. The distance
recursion and matching count use exact fractions at arbitrarily large k.
"""
from fractions import Fraction
from math import comb, factorial, prod, sqrt

import numpy as np
from numpy.polynomial.legendre import legval

if __package__:
    from .blade_joint import slice_frame
else:
    from blade_joint import slice_frame


def two_steps(k, r):
    """Probability of predecessor r-1 in the positive domino vector."""
    return Fraction(r*(k+r+1), k*(2*r+1))


def endpoint(k, r):
    """Squared norm in spin r for k copies of the symmetric split pair."""
    if (k-r) % 2 or not 0 <= r <= k:
        return Fraction(0)
    return Fraction((2*r+1)*factorial(k),
                    prod(range(k-r, 0, -2))*prod(range(k+r+1, 0, -2)))


def domino(word):
    """Positive Young amplitude, conditioned on the spin endpoint."""
    k = len(word)//2
    r = k-word.count(2)
    p = Fraction(1)
    for i in range(k, 0, -1):
        a, b = word[2*i-2:2*i]
        if a != b:
            return 0.
        down = two_steps(i, r)
        p *= down if a == 1 else 1-down
        r += -1 if a == 1 else 1
    return sqrt(p)


def paired(z):
    return sum(i % 2 == 0 and i+1 in z for i in z)


def radial_frames(k):
    """Return orbit and spherical isometries, and the slice frame."""
    subsets, labels, w = slice_frame(2*k, k)
    counts = [paired(s) for s in subsets]
    orbits = np.eye(k//2+1)[counts]
    orbits /= np.linalg.norm(orbits, axis=0)
    v = np.zeros((len(labels), k//2+1))
    for i, (shape, word) in enumerate(labels):
        r = shape[0]-k
        if (k-r) % 2 == 0:
            v[i, r//2] = domino(word)
    return orbits, v, w


def legendre_column(k, x):
    """Weight-zero projection of the rotated split-pair state, in spin order."""
    return np.array([(-1)**((k-r)//2)*sqrt(endpoint(k, r))*legval(x, [0]*r+[1])
                     for r in range(k % 2, k+1, 2)])


def distance_sign(k, d):
    """Average f(S) f(T) at fixed slice distance d, by matching crossings."""
    if not 0 <= d <= k:
        raise ValueError("distance out of range")
    d = min(d, k-d)  # complementing one word preserves the sign
    return sum(Fraction((-1)**l*comb(d, l)*comb(k-d, l)*factorial(2*l)
                        * prod(range(2*(d-l)-1, 0, -2)),
                        prod(range(2*k-1, 2*(k-d-l)-1, -2)))
               for l in range(d+1))


def spherical(k, r, degree):
    """Zonal Johnson eigenfunction at distances up to degree."""
    a = r*(r+1)-k
    values = [Fraction(1)]
    for d in range(min(k, degree)):
        prev = values[d-1] if d else 0
        values.append(((a-2*d*(k-d))*values[d]-d*d*prev)/(k-d)**2)
    return values


def conditional_moments(k, r, degree):
    """Tr(P_r Y^m)/d_r, for m from 0 to degree, via shell sums for X^m."""
    factors = [a*distance_sign(k, d) for d, a in enumerate(spherical(k, r, degree))]
    weights = [Fraction(1)]
    values = []
    for m in range(degree+1):
        values.append(sum(a*b for a, b in zip(weights, factors)))
        if m == degree:
            break
        out = [Fraction(0)] * min(k+1, m+2)
        for d, w in enumerate(weights):
            if d:
                out[d-1] += w*d*d/k
            out[d] += w*(k+2*d*(k-d))/k
            if d < k:
                out[d+1] += w*(k-d)**2/k
        weights = out
    return values


def product_moments(k, r, j):
    """Mean and variance of A/k^2 after multiplying spin r by spin j."""
    a = Fraction(1, k*k)
    b = 2*(k-1)*a
    c = 1-a-b
    alpha = (r*(r+1)-k)*a
    gamma = (j*(j+1)-k)*a
    mean = alpha*gamma
    second = a + b*mean + (alpha**2-b*alpha-a)*(gamma**2-b*gamma-a)/c
    return mean, second-mean**2


if __name__ == "__main__":
    for k in (100, 1000, 10000, 100000):
        values = conditional_moments(k, int(sqrt(k)), 6)
        print(k, "relative errors in moments 1 to 6",
              " ".join(f"{float(v/factorial(m)-1):+.6g}"
                       for m, v in enumerate(values) if m))
