"""Tiny tensor checks for the compact shifted readout.

This reference works in dense fixed-weight word coordinates. It compares
Bell-supported carries and one-site changes with actual projected frames.
"""
from functools import cache
from itertools import combinations, product
from math import prod, sqrt

import numpy as np

from .mixed_spin import shifted_words
from .spin_phase import gamma


def leading_squared(shape, t):
    x = shape[t]
    return prod((a-x-1)*(a+x)/((a-x)*(a+x+1)) for a in shape[:t])


def dimension_ratio(shape, t):
    """Shifted dimension after removing corner t, divided by the current one."""
    x = shape[t]-1
    return (x+1)/sum(shape)*prod(abs(x-y)*(x+1+y)/(abs(x+1-y)*(x+y))
                                 for i, y in enumerate(shape) if i != t and y)


def predecessor(shape, t):
    return shape[:t]+(shape[t]-1,)+shape[t+1:]


@cache
def words(shape):
    return tuple(w for w in product(range(len(shape)), repeat=sum(shape))
                 if all(w.count(j) == x for j, x in enumerate(shape)))


def project(a, eig):
    values, u = np.linalg.eigh(a)
    v = u[:, abs(values-eig) < 1e-8]
    return v @ v.conj().T


def up(shape, t):
    """Unnormalized even or odd single root (0,1) as a color operator."""
    return shape[:0] + (shape[0]+t, shape[1]-t) + shape[2:]


class Highest:
    def __init__(self, n):
        self.axes = gamma(n+n % 2)
        self.d = len(self.axes[0])
        self.eye = np.eye(self.d, dtype=complex)
        self.jm = cache(self._jm)
        self.frame = cache(self._frame)
        self.corner = cache(self._corner)

    def _jm(self, shape):
        w = words(shape)
        h = np.zeros((len(w), self.d, len(w), self.d), complex)
        n = sum(shape)
        for col, v in enumerate(w):
            for i in range(n-1):
                swapped = v[:i]+v[-1:]+v[i+1:-1]+v[i:i+1]
                h[w.index(swapped), :, col, :] += (self.axes[n-1]-self.axes[i])/sqrt(2)
        return h.reshape(len(w)*self.d, -1)

    def _corner(self, shape, t):
        h = self.jm(shape)
        x = shape[t]-1
        return project(h @ h, x*(x+1)/2)

    def cartan(self, shape, i):
        e = np.eye(len(words(shape)))
        return sum(np.kron(np.diag([v[j] == i for v in words(shape)]), self.axes[j])
                   for j in range(sum(shape)))/sqrt(shape[i])

    def append(self, shape, t):
        old = predecessor(shape, t)
        matrix = np.array([[w == v+(t,) for v in words(old)] for w in words(shape)])
        return np.kron(matrix, self.eye)

    def rotor(self, path):
        t, j = path[-1]
        x = j-t
        if not x:
            return self.eye
        theta = sqrt(x/(x+1))
        z = self.axes[len(path)-1]
        a = self.axes[path.index((t, t))]
        return ((1+theta)*self.eye+z @ a/sqrt(x+1))/sqrt(2+2*theta)

    def _frame(self, shape, path):
        if not path:
            return self.eye
        t = path[-1][0]
        a = self.append(shape, t)
        v = self.frame(predecessor(shape, t), path[:-1])
        f = self.corner(shape, t) @ a @ v @ self.rotor(path)
        return f/sqrt(np.linalg.norm(f)**2/self.d)

    def blades(self, shape, path):
        """Pairs of internal and external even Cartan products on a path."""
        active = range(sum(x > 0 for x in shape))
        for k in range(0, len(active)+1, 2):
            for subset in combinations(active, k):
                internal = np.eye(len(words(shape))*self.d)
                external = self.eye
                for a in subset:
                    internal = internal @ self.cartan(shape, a)
                    external = external @ self.axes[path.index((a, a))]
                yield internal, external

    def odd_or_even(self, shape, sign, odd):
        source, dest = words(shape), words(up(shape, sign))
        h = np.zeros((len(dest), self.d, len(source), self.d), complex)
        a, b = (0, 1) if sign == 1 else (1, 0)
        for col, w in enumerate(source):
            for i, x in enumerate(w):
                if x == b:
                    swapped = w[:i]+(a,)+w[i+1:]
                    h[dest.index(swapped), :, col, :] += self.axes[i] if odd else self.eye
        return h.reshape(len(dest)*self.d, -1)

    def isometry(self, shape, lower):
        """A valid highest-to-ordinary intertwiner on the full shifted shape."""
        paths = shifted_words(tuple(x for x in shape if x))
        f = np.hstack([self.frame(shape, path) for path in paths])
        if not lower:
            return f @ f.conj().T
        a = self.odd_or_even(shape, -1, True)
        back = self.odd_or_even(up(shape, -1), 1, False)
        column = project(back.conj().T @ back, 0) @ a @ self.cartan(shape, 0) @ f
        u, singular, vh = np.linalg.svd(column, full_matrices=False)
        assert min(singular) > 1e-8
        return (u @ vh) @ f.conj().T

    def split(self, shape, path, y, lower=False):
        """Split the whole encoded Bell sum as pairs (old loose map, spin)."""
        n = sum(shape)
        row = path[-1][0]
        old = predecessor(shape, row)
        dnew = 2**(sum(x > 0 for x in shape)-1)
        dold = 2**(sum(x > 0 for x in old)-1)
        gnew = len(shifted_words(shape))
        r = self.rotor(path)
        jm = self.jm(up(shape, -int(lower)))
        x = old[row]
        left = project(jm @ jm, x*(x+1)/2)
        z = self.axes[n-1]
        zl = np.kron(np.eye(len(y)//self.d), z)
        zr = np.kron(np.eye(len(words(old))), z)
        a = self.append(shape, row)
        terms = []
        for inside, outside in self.blades(shape, path):
            coefficient = left @ y @ inside @ a / sqrt(gnew*dnew)
            rotated = r @ outside.conj().T
            conjugate = zl @ coefficient @ zr
            even = (coefficient+conjugate)/2
            odd = (coefficient-conjugate) @ zr/2
            for b, c in self.blades(old, path[:-1]):
                scale = 1/(dold*sqrt(2))
                terms.append((scale*even @ b, c.conj().T @ rotated))
                terms.append((scale*odd @ self.cartan(old, 0) @ b,
                              c.conj().T @ self.axes[0] @ z @ rotated))
        return terms
