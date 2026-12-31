"""All physical ranks of the sign spectator after a parity twist.

Dense checks. The proposed circuit evaluates only single-edge moves and
marked transpositions on a partial matching.
"""
from math import comb, sqrt

import numpy as np
from scipy.linalg import polar

from .frame_algebraic import masks, rooks, swap


def hamiltonian(k, t):
    """Return the scaled total transposition sum and its commutator [D,H]."""
    names = rooks(k)
    ids = {y: j for j, y in enumerate(names)}
    h = np.zeros((len(names), len(names)))
    b = np.zeros_like(h)
    for j, y in enumerate(names):
        holes = k-len(y)
        h[j, j] = holes-t*t*comb(holes+1, 2)
        u, v = masks(y)
        for i in range(k):
            if i not in u:
                for l in range(k):
                    if l not in v:
                        pos = ids[tuple(sorted(y+((i, l),)))]
                        gap = sqrt(1-(holes-1)*t*t)
                        h[pos, j] = h[j, pos] = t*gap
                        b[pos, j] = 1/gap
                        b[j, pos] = -1/gap
            for l in range(i):
                if i in v or l in v:
                    h[ids[swap(y, 1, l, i)], j] += t*t
                if (i in u) != (l in u):
                    h[ids[swap(y, 0, l, i)], j] += t*t
    return h, b


def incidence(k, t):
    names = rooks(k)
    z = np.zeros((len(names),)*2)
    for i, y in enumerate(names):
        for j, x in enumerate(names):
            if set(x).issubset(y):
                coeff = 1.
                for a in range(k-len(y), k-len(x)):
                    coeff *= t/sqrt(1-a*t*t)
                z[i, j] = coeff
    return z


def rank_polar(k, t):
    """Orthogonalize by degree. Use the polar inside each full rank."""
    z = incidence(k, t)
    out = np.zeros_like(z)
    for r in range(k+1):
        idx = [j for j, x in enumerate(rooks(k)) if len(x) == r]
        block = z[:, idx]
        out[:, idx] = polar(block-out @ (out.T @ block))[0]
    return out


def flow(k, t):
    h, b = hamiltonian(k, t)
    val, u = np.linalg.eigh(h)
    gaps = abs(val[:, None]-val)
    kernel = np.divide(1., gaps, out=np.zeros_like(gaps), where=gaps > .5)
    return u @ (kernel*(u.T @ b @ u)) @ u.T


def frames(p, k, omega):
    """Independent physical coefficients after twisting both axes by parity."""
    from math import factorial
    from . import square_recoupling as sr
    from .frame_algebraic import falling, representative
    from .merge_telescope import _embedding

    r = sum(omega)
    h = k-r
    t = tuple(x+1 for x in omega)+(1,)*(p+h-len(omega))
    types = [a for a in sr.shapes(k) if sr.subduction((1,)*h, omega, a)]
    left = {a: _embedding((1,)*p, a, t) for a in types}

    def induce(a, active):
        order = tuple(i for i in range(k) if i not in active)+active
        return (sqrt(sr.dim(a)/(comb(k, h)*sr.dim(omega))) *
                sr.action((), a, order) @ _embedding((1,)*h, omega, a))

    def parity(g):
        return (-1)**sum(b < a for i, a in enumerate(g) for b in g[i+1:])

    for a in types:
        for b in types:
            src, dst = [], []
            for y in rooks(k):
                rep = tuple(i-1 for i in representative(p, k, y))
                vol = factorial(p)*falling(p, k-len(y))
                dst.append((sqrt(vol*float(sr.density(t)))*parity(rep) *
                            left[a].T @ sr.action((), t, rep) @ left[b]).ravel())
                if len(y) == r:
                    u, v = masks(y)
                    perm = dict((j, i) for i, j in y)
                    g = tuple(u.index(perm[j]) for j in v)
                    src.append((sqrt(sr.density(omega))*parity(rep) *
                                induce(a, u) @ sr.action((), omega, g) @
                                induce(b, v).T).ravel())
                else:
                    src.append(np.zeros(sr.dim(a)*sr.dim(b)))
            yield a, b, np.stack(src), np.stack(dst)
