"""A mask-completion shortcut and a hole-number bound for the signed flow."""
from math import factorial, sqrt
from itertools import permutations

import numpy as np
from scipy.linalg import polar

from .frame_algebraic import rooks, falling, masks, swap
from .merge_flow import hamiltonian


def completion(k):
    """Maps a matching to the uniform superposition of extensions, plus mask."""
    names = rooks(k)
    ids = {y: i for i, y in enumerate(names)}
    u = np.zeros((factorial(k), 2**k, len(names)))
    for row, g in enumerate(permutations(range(k))):
        for b in range(2**k):
            y = tuple(sorted((g[j], j) for j in range(k) if b >> j & 1))
            u[row, b, ids[y]] = 1/sqrt(factorial(k-len(y)))
    return u


def mask_incidence(k, p):
    z = np.zeros((2**k,)*2)
    for b in range(2**k):
        h = k-b.bit_count()
        for c in range(2**k):
            if b & c == b:
                j = (b ^ c).bit_count()
                z[c, b] = sqrt(falling(h, j)/falling(p-h+j, j))
    return z


def mask_polar(k, p):
    z = mask_incidence(k, p)
    out = np.zeros_like(z)
    for r in range(k+1):
        idx = [b for b in range(2**k) if b.bit_count() == r]
        a = z[:, idx]
        out[:, idx] = polar(a-out @ (out.T @ a))[0]
    return out


def block(k, p):
    j = completion(k)
    v = mask_polar(k, p)
    return (j.transpose(0, 2, 1) @ v @ j).sum(axis=0)


def square(k, t):
    """Independent two incidence operators for the shifted Hamiltonian."""
    names = rooks(k)
    ids = {y: i for i, y in enumerate(names)}
    n = len(names)
    a = np.zeros((k*n, n))
    b = np.zeros_like(a)
    central = np.zeros((n, n))
    for j, y in enumerate(names):
        h = k-len(y)
        occupied = masks(y)[1]
        for i in range(k):
            if i not in occupied:
                a[k*j+i, j] = sqrt(1-(h-1)*t*t)
            else:
                u = tuple(e for e in y if e[1] != i)
                b[k*ids[u]+i, j] = t
            for l in range(i):
                central[ids[swap(y, 1, i, l)], j] += 1
    hprime = hamiltonian(k, t)[0]-t*t*central+k*t*t*np.eye(n)
    return hprime, a, b
