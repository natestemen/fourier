"""Small checks for all fixed initial hole counts at equal cuts."""
from collections import defaultdict
from itertools import combinations
from math import comb, prod, sqrt

import numpy as np

from . import merge_angular as ma, square_recoupling as sr


def gram_factor(k, lam, a, b):
    """Inverse diagonal Gram square root after removing earlier images."""
    h = k-sum(lam)
    z = k+h
    c = prod((z+i)/(z+i-size) for i, size in enumerate(lam, 1))
    def g(t):
        return prod(z-x for x in ma.difference(t, lam))/ma.falling(z, h)
    return sqrt(c*ma.falling(k, h)/(ma.falling(z, h)*g(a)*g(b)))


def deletion(k, h, ell):
    return np.array([[set(y) <= set(x) for x in ma.labels(k, k-h)]
                     for y in ma.labels(k, k-h-ell)], float)/sqrt(ma.falling(k-h, ell))


def local_scale(lam, nu, a, b):
    def weight(rho):
        return prod(1+1/(y-x) for x in ma.difference(lam, nu)
                    for y in ma.difference(rho, lam))
    return sqrt(sr.dim(nu)/sr.dim(lam)*weight(a)*weight(b))


def _choices(n, h, slots, scale, denom):
    # Each new hole either stays put or exchanges with an earlier slot.
    old = {tuple(range(n+h)): 1.}
    for i in range(n, n+h):
        new = defaultdict(float)
        for word, weight in old.items():
            new[word] += scale*weight
            for j in slots+tuple(range(n, i)):
                data = list(word)
                data[i], data[j] = data[j], data[i]
                new[tuple(data)] -= weight/denom
        old = new
    return old


def buffered_column(n, h, ell, w, scale=1.5):
    """For diagonal input, fix deleted slots and average the buffer.

    Omit 1/sqrt((n)_ell), which is independent of the buffer.
    """
    kept = tuple(range(ell, n))
    out = defaultdict(float)
    buffers = list(combinations(kept, w-ell))
    for buf in buffers:
        choices = _choices(n, h, tuple(range(ell))+buf, scale, w+h)
        partial = defaultdict(float)
        for word, weight in choices.items():
            partial[tuple(word[i] for i in kept)] += weight
        for a, v in partial.items():
            for b, u in partial.items():
                out[tuple(sorted(zip(a, b)))] += v*u/len(buffers)
    return out


def weights(n, h, sizes):
    x = 1/(n+h)
    nodes = [1/(w+h) for w in sizes]
    return [prod((x-z)/(y-z) for z in nodes if z != y) for y in nodes]


def cubic_sizes(n, h, ell):
    """Use reciprocal buffer nodes close to equally scaled integer cubes."""
    m = 2*h+1
    radius = max(m**3*(ell+h), 32*m**4*(1+(m-1).bit_length()))
    if n+h <= radius:
        return [n]
    return [(radius+i**3-1)//i**3-h for i in range(1, m+1)]


def projection_loss(k, h):
    """Squared norm ratio on the trivial pair, evaluated as exact integers."""
    from fractions import Fraction
    num = (2*h+1)*comb(2*h, h)**2*sum(
        prod(range(j-h+1, j+1))**2 for j in range(h, k+1)
    )
    den = prod(range(k-h+1, k+h+2))
    return Fraction(num, den)
