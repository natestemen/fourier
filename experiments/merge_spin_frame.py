"""Finite spin changes of basis for the high slots in the signed exit."""
from itertools import combinations, product
from math import factorial, sqrt

import numpy as np
from scipy.linalg import expm

from .merge_exit import exchange, high_seed
from .pieri_stream import skew_weight
from .strip_exchange import _paths


def words(m):
    """Physical high-slot order. One means spin up, zero means spin down."""
    return tuple(product((0, 1), repeat=m))


def reverse_frame(h, l, m):
    """Columns indexed by original high-row paths. Rows are uncoupled bit strings."""
    if m > h:
        raise ValueError("the reverse spin must have enough symmetric letters")
    t = 2*h+l
    mu = (m+l)/2
    frame = np.zeros((2**m, 2**m))
    for col, rows in enumerate(product((1, 2), repeat=m)):
        for i, bits in enumerate(words(m)):
            j = t/2
            z = mu - sum(bits) + m/2
            x = 1.
            for row, up in reversed(list(zip(rows, bits, strict=True))):
                z += up-.5
                d = j+.5
                p = (d+z)/(2*d)
                if row == 2:
                    x *= sqrt(p if up else 1-p)
                    j += .5
                else:
                    x *= -sqrt(1-p) if up else sqrt(p)
                    j -= .5
            frame[i, col] = x
    return frame


def swap(m, i, j):
    """Ordinary interchange on the qubits."""
    mat = np.zeros((2**m, 2**m))
    basis = words(m)
    for col, x in enumerate(basis):
        y = list(x)
        y[i], y[j] = y[j], y[i]
        mat[basis.index(tuple(y)), col] = 1.
    return mat


def symmetric_sum(h, l, m, i):
    """Sum of swaps of high i with all t symmetric qubits, on the Dicke sector."""
    t = 2*h+l
    basis = words(m)
    mat = np.zeros((len(basis),)*2)
    for j, x in enumerate(basis):
        down = h-m+sum(x)
        mat[j, j] = t-down if x[i] else down
        if not x[i]:
            other = basis.index(x[:i]+(1,)+x[i+1:])
            mat[j, other] = mat[other, j] = sqrt((down+1)*(t-down))
    return mat


def spin_projector(k, h, l, m):
    """Evaluate the analytic continuation using spin operators only."""
    a, t, mu = k-l-m, 2*h+l, (l+m)/2
    ident = np.eye(2**m)
    up = np.diag([float(x[0]) for x in words(m)])
    # S²+1/4 for the t symmetric qubits and m-1 later high slots.
    d2 = ident*((t+1)**2/4 + 3*(m-1)/4)
    for j in range(1, m):
        d2 += symmetric_sum(h, l, m, j) - (t/2)*ident
    for i, j in combinations(range(1, m), 2):
        d2 += swap(m, i, j)-ident/2
    star = symmetric_sum(h, l, m, 0) + sum(swap(m, 0, i) for i in range(1, m))
    skew = up @ star - star @ up
    eig, u = np.linalg.eigh(d2)
    y = a+1+mu
    xi = 1/np.sqrt(2*(a+1)*(y+np.sqrt(y*y-eig)))
    lam = np.sqrt(eig-mu*mu)
    weight = np.arcsin(lam*xi)/lam
    w = expm(((u*weight) @ u.T) @ skew)
    return w @ up @ w.T, skew


def seed_from_spin(k, h, l, m):
    """Reweight the all-down spin vector by the total-spin factorial ratio."""
    f = reverse_frame(h, l, m)
    weights = []
    for rows in product((1, 2), repeat=m):
        j2 = 2*h+l+rows.count(2)-rows.count(1)
        mu2 = l+m
        num = factorial(k+(j2-mu2)//2+1)*factorial(k-(j2+mu2)//2)
        den = factorial(k+1)*factorial(k-mu2)
        weights.append(sqrt(num/den))
    vec = f @ (np.array(weights)*f[0])
    return vec/np.linalg.norm(vec)


def young_reference(k, h, l, m):
    """Embed X,P invariant lines in actual skew Young paths. Project X plus slot one."""
    a = k-m-l
    top = k+h, k-h-l
    paths = _paths((a,), top)
    rows = list(product((1, 2), repeat=m))
    basis = np.zeros((len(paths), len(rows)))
    for i, (w, c) in enumerate(paths):
        basis[i, rows.index(w[k:])] = skew_weight(c[:k], 1)
    moved = basis
    for i in reversed(range(k)):
        moved = exchange(paths, i) @ moved
    first = moved[[w[0] == 1 for w, _ in paths]]
    _, seed = high_seed(k, h, l, m+l)
    return first.T @ first, basis.T @ seed, basis, paths
