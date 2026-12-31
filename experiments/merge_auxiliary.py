"""Independent open-index algebra and small-reservoir checks."""
from itertools import combinations, permutations, product
from math import sqrt

import numpy as np

from .merge_vacuum import moves


def open_indices(k, f, g):
    """Test adjoint actions on noncommuting matrices, leaving every auxiliary index open."""
    # Use two bosons per mode as a cutoff. Test the CCR away from its upper boundary.
    d = k+1
    slots = len(f)
    words = list(product(range(d), repeat=slots))
    ids = {x: i for i, x in enumerate(words)}
    bos = list(product(range(3), repeat=k))
    idx = {x: i for i, x in enumerate(bos)}
    dim = len(words)*len(bos)
    b = []
    for a in range(d):
        mat = np.zeros((len(bos), len(bos)))
        for j, x in enumerate(bos):
            if a and x[a-1]:
                y = x[:a-1]+(x[a-1]-1,)+x[a:]
                mat[idx[y], j] = sqrt(x[a-1])
        b.append(np.kron(np.eye(len(words)), mat))

    def swap_sum(weight, i, j):
        mat = np.zeros((len(words), len(words)), dtype=complex)
        for col, x in enumerate(words):
            for q, value in enumerate(x):
                if value == i:
                    mat[ids[x[:q]+(j,)+x[q+1:]], col] += weight[q]
        return np.kron(mat, np.eye(len(bos)))

    insert = sum(swap_sum(f, 0, a) @ b[a] for a in range(1, d))
    good = np.tile([max(x) < 2 for x in bos], len(words))
    ccr, star = [], []
    for i in range(d):
        rhs = swap_sum(f, 0, i) if i else 0.
        ccr.append((insert @ b[i].T-b[i].T @ insert-rhs)[:, good])
        for j in range(d):
            s = swap_sum(g, i, j)
            expected = -b[i] @ swap_sum(f*g, 0, j)
            if not j:
                expected += sum(swap_sum(f*g, i, a) @ b[a] for a in range(1, d))
            star.append(insert @ s-s @ insert-expected)
    return np.max(np.abs(ccr)), np.max(np.abs(star))


def enlarged(k, extras):
    """Use the entire matching space including nonsymmetric extra sources."""
    names = [tuple(zip(t, s, strict=True)) for n in range(k+1)
             for t in combinations(range(k), n)
             for s in permutations(range(k+extras), n)]
    index = {x: i for i, x in enumerate(names)}
    real = np.zeros((len(names),)*2)
    extra = np.zeros_like(real)
    for i, x in enumerate(names):
        for l, (_, source) in enumerate(x):
            a = real if source < k else extra
            a[i, index[x[:l]+x[l+1:]]] = 1/sqrt(k)
    n = np.array(list(map(len, names)))
    b = np.array([sum(i >= k for _, i in x) for x in names])
    # Average the full bracket and the source-sign conjugate, then remove count phases.
    def bracket(a):
        return a @ a.T - a.T @ a
    averaged = (bracket(real+extra)+bracket(real-extra))/2
    corrected = averaged-np.diag((n-(k-n)*(k-n+extras)+b*(extras-b))/k)
    return names, moves(k, names), corrected, extra, b


def filtered(x, a, k, s):
    eig, vec = np.linalg.eigh(x)
    gap = eig[:, None]-eig
    return vec @ ((vec.T @ a @ vec)/np.maximum(1/k, 1+s*s*(gap+2/k))) @ vec.T
