"""Finite separated representations and a local calculation of their cocycle.

The dense reference uses z=1/k instead of s=M/k. Content offsets, event
orders, and the small connected support patterns can be checked separately.
"""
from functools import cached_property, lru_cache
from itertools import combinations, permutations, product
from math import comb, factorial, sqrt

import numpy as np

from .strip_exchange import _paths


def crossings(g):
    """Inversions of destination names in insertion-sort order."""
    for i in range(len(g)):
        for j in reversed(g[:g.index(i)]):
            if j > i:
                yield i, j


def left_of(g, i, j, v):
    """Uses only the relative initial order of j and v and their names."""
    assert v not in (i, j)
    return v < i or g.index(v) < g.index(j)


def series_bracket(generator, seed):
    """Taylor polynomials of exp(ad_G) on a Taylor polynomial of the seed."""
    out = seed.copy()
    layer = seed.copy()
    for n in range(1, len(seed)):
        new = np.zeros_like(seed)
        for a, term in enumerate(generator[1:], 1):
            if a >= len(seed):
                break
            inner = layer[:-a]
            new[a:] += (term @ inner - inner @ term)/n
        out += new
        layer = new
    return out


class Separated:
    """Every mixed pattern, high path and low Young path at the chosen counts."""

    def __init__(self, h, m, rho):
        self.h = h
        self.m = m
        self.l = sum(rho)
        self.r = r = self.l+m
        assert m <= h
        paths = []
        for low in combinations(range(r), self.l):
            for word, c in _paths((), rho):
                for high in product((1, 2), repeat=m):
                    low_steps = iter(zip(word, c, strict=True))
                    high_steps = iter(high)
                    # Keep only the offsets from k for the two high rows.
                    shape = [h-high.count(1), -h-self.l-high.count(2)]
                    w, contents = [], []
                    for i in range(r):
                        if i in low:
                            row, value = next(low_steps)
                            w.append(row+2)
                            contents.append(value-2)
                        else:
                            row = next(high_steps)
                            shape[row-1] += 1
                            w.append(row)
                            contents.append(shape[row-1]-row)
                    paths.append((tuple(w), tuple(contents)))
        self.ids = {w: j for j, (w, _) in enumerate(paths)}
        self.paths = paths
        self.eye = np.eye(len(paths))
        self.zeros = np.zeros_like(self.eye)
        self.n = [np.diag([float(w[i] > 2) for w, _ in paths]) for i in range(r)]

    def adjacent(self, i, z):
        """Direct Young block, no moving frame or spin-star formula."""
        mat = self.zeros.copy()
        for j, (w, c) in enumerate(self.paths):
            x = int(w[i] > 2)-int(w[i+1] > 2)
            gap = c[i+1]-c[i]
            value = z/(x+z*gap) if x else 1/gap
            mat[j, j] = value
            if abs(value) < 1:
                other = w[:i]+(w[i+1], w[i])+w[i+2:]
                mat[self.ids[other], j] = sqrt(1-value**2)
        return mat

    def direct(self, g, z):
        data = list(g)
        out = self.eye
        for i in range(self.r):
            while data.index(i) > i:
                j = data.index(i)
                out = self.adjacent(j-1, z) @ out
                data[j], data[j-1] = data[j-1], data[j]
        return out

    @lru_cache(maxsize=128)
    def swap(self, i, j):
        names = list(range(self.r))
        names[i], names[j] = names[j], names[i]
        return self.direct(names, 0.)

    def pair_star(self, i, j, low):
        masks = self.n if low else [self.eye-v for v in self.n]
        return masks[i] @ masks[j] @ self.swap(i, j)

    @cached_property
    def spin_stars(self):
        """Recover reference-spin stars by subtracting the canonical suffix."""
        stars = []
        for i in range(self.r):
            j_hi = np.diag([float((self.h-2-c[i]) if w[i] <= 2 else 0)
                            for w, c in self.paths])
            for v in range(i+1, self.r):
                j_hi -= self.pair_star(i, v, False)
            stars.append(j_hi)
        return stars

    def event(self, g, i, j):
        delta = self.h*self.eye-self.spin_stars[i]-self.spin_stars[j]
        for v in range(self.r):
            if v not in (i, j):
                prefix = left_of(g, i, j, v)
                for anchor in (i, j):
                    delta -= self.pair_star(anchor, v, prefix)
        return delta, (self.n[i]-self.n[j]) @ self.swap(i, j)

    def frame(self, g, z):
        """Both moving frame W and C = derivative(W) W^T, using event stars."""
        w, c = self.eye, self.zeros
        for i, j in crossings(g):
            delta, b = self.event(g, i, j)
            values, u = np.linalg.eigh(delta)
            x = z/(1+z*values)
            rate = 1/((1+z*values)**2*np.sqrt(1-x*x))
            add = (u*rate) @ u.T @ b
            mat = self.eye + (u*x) @ u.T @ b + (u*(1-np.sqrt(1-x*x))) @ u.T @ b @ b
            w, c = mat @ w, mat @ c @ mat.T+add
        return w, c

    def cocycle(self, z):
        return sum(self.frame(g, z)[1] for g in permutations(range(self.r)))/factorial(self.r)

    def series(self, g, order):
        """Coefficients of C_g in z, updating one event by nested commutators."""
        c = np.zeros((order, len(self.eye), len(self.eye)))
        for i, j in crossings(g):
            delta, b = self.event(g, i, j)
            powers = [b]
            for _ in range(order):
                powers.append(-delta @ powers[-1])
            generator = np.zeros((order+1, len(self.eye), len(self.eye)))
            for d in range(1, order+1):
                for v in range(1, d+1, 2):
                    arc = comb(v-1, (v-1)//2)/(v*2**(v-1))
                    generator[d] += arc*comb(d-1, v-1)*powers[d-v]
            c = series_bracket(generator, c)
            c += np.arange(1, order+1)[:, None, None]*generator[1:]
        return c

    def first(self, z):
        """First-letter projector in path coordinates at arbitrary real z."""
        out = self.zeros.copy()
        for j, (w, _) in enumerate(self.paths):
            if w[0] != 1:
                continue
            other = self.ids[(2,)+w[1:]]
            a = -self.r
            u = self.h-w[1:].count(1)
            b = -self.h-self.l-w[1:].count(2)
            # u, b and a are offsets from k.
            p = (1+z*b)*(u-a)/((1+z*(a+1))*(u-b+1))
            out[j, j] = 1-p
            out[other, other] = p
            out[j, other] = out[other, j] = -sqrt(p*(1-p))
        return out

    def width(self, z):
        out = self.zeros.copy()
        for i in range(self.r):
            g = (i,)+tuple(j for j in range(self.r) if j != i)
            w = self.frame(g, z)[0] @ self.direct(g, 0.)
            out += w @ self.first(z) @ w.T
        return out
