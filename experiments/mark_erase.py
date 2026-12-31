"""Small exterior-matrix reference for the finite-window point decoder."""
from itertools import combinations
from math import sqrt

import numpy as np


def occupied(lam, n):
    """Sites -n through n-1 in increasing order, shifted to zero indexing."""
    return tuple((lam[i] if i < len(lam) else 0) + n-i-1
                 for i in reversed(range(n)))


def contrasts(m, x):
    """U on [0,m), with the break at x."""
    u = np.eye(m)
    for t in range(m):
        if t == x:
            u[:, t] = np.arange(m) < x
        elif t == x-1:
            u[:, t] = np.arange(m) >= x
        elif t < x-1:
            u[t+1:x, t] = -1/(x-1-t)
        else:
            u[x:t, t] = -1/(t-x)
    return u / np.linalg.norm(u, axis=0)


def subdet(u, rows, cols):
    return np.linalg.det(u[np.ix_(rows, cols)])


def subsets(m):
    """Binary index in wire order, first site most significant."""
    return [tuple(t for t in range(m) if i & (1 << (m-1-t)))
            for i in range(1 << m)]


def lift(u):
    basis = subsets(len(u))
    return np.array([[subdet(u, row, col) if len(row) == len(col) else 0.
                      for col in basis] for row in basis])


def annihilate(m):
    """Annihilation in the unnormalized all-ones mode."""
    c = np.zeros((1 << m, 1 << m))
    for i, s in enumerate(subsets(m)):
        for j, t in enumerate(s):
            c[i ^ (1 << (m-1-t)), i] = (-1)**j
    return c


def laplacian(m, cutoff):
    mask = np.array([sum(s) < cutoff for s in subsets(m)])
    restricted = annihilate(m) * mask
    return restricted.T @ restricted


def labels(m, cutoff):
    for k in range(m+1):
        for s in combinations(range(m), k):
            if sum(s) == cutoff:
                for x in s:
                    if x > 0 and x-1 not in s:
                        yield s, x


def weighted(d, length):
    """Equation (3), sentinel last."""
    u = np.eye(d+1)
    for t in range(d):
        mass = d-1-t+length
        u[t+1:d, t] = -1/mass
        u[d, t] = -sqrt(length)/mass
    u[:, d] = 1.
    u[d, d] = sqrt(length)
    return u / np.linalg.norm(u, axis=0)


def chain(d, length):
    """Weighted sentinel implemented by the passing memory."""
    u = np.eye(d+1)[[d, *range(d)]]
    for t in range(d):
        q = 1/sqrt(length+d-t)
        p = sqrt(1-q*q)
        u[t:t+2] = np.array([[q, p], [p, -q]]) @ u[t:t+2]
    return u


def extension(m, d, x, right):
    """Equations (4)-(5), outside the spectral projection at x."""
    length = m-x if right else x
    v = lift(weighted(d, length))
    fixed = int(not right)
    stay = v[fixed::2, fixed::2]
    change = v[1-fixed::2, fixed::2]
    op = annihilate(m)
    if right:
        op = op.T
    return np.kron(stay, np.eye(1 << m)) + np.kron(change, op/sqrt(length))


def trim_pair(m, d, cutoff, right):
    """Input and output columns with the same labels, plus the spectral sum."""
    n = m+d
    order = list(reversed(range(m, n))) + list(range(m)) if right else list(range(n))
    perm = lift(np.eye(n)[order])
    old = []
    new = []
    block = np.zeros_like(perm)
    shift = 0 if right else d
    basis = subsets(n)
    c = np.kron(np.eye(1 << d), annihilate(m))
    mask = [sum(order[t] for t in s) < cutoff for s in basis]
    vals, vecs = np.linalg.eigh((c*mask).T @ (c*mask))
    for x in range(1, m):
        eig = vecs[:, np.isclose(vals, x)]
        block += extension(m, d, x, right) @ eig @ eig.T
        local = np.eye(n)
        local[shift:shift+m, shift:shift+m] = contrasts(m, x)
        large = contrasts(n, shift+x)
        for s, mark in labels(n, cutoff):
            if mark != shift+x:
                continue
            for u, out in ((local, old), (large, new)):
                out.append([subdet(u, row, s) if len(row) == len(s) else 0.
                            for row in basis])
    return np.array(old).T, np.array(new).T, perm.T @ block @ perm
