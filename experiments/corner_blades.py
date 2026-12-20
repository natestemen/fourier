"""Compressed suffix volumes and a real-vector model for square gauge alignment."""
from itertools import combinations, permutations
from math import asin, ceil, pi, prod, sin, sqrt

import numpy as np

from .mixed_spin import pair_scalars
from .spin_phase import gamma
from .square_frame import gram, weight


def return_factor(corners):
    """Product of crossing probabilities, excluding the wedge length."""
    return prod(1/(1+float(weight(i, j))) for i, j in combinations(corners, 2))


def traced_volume(corners):
    """Compute the suffix spin trace independently by transporting the last axis.

    The input frame is Cholesky in the requested order. Only the active
    orders and their Clifford registers are built. Odd lengths use a dummy axis.
    """
    r = len(corners)
    if not 1 <= r <= 5 or len(set(corners)) != r or min(corners) < 0:
        raise ValueError("one to five distinct corners required")
    spin = gamma(r+r%2)
    d = len(spin[0])
    tabs = list(permutations(corners))
    indices = {t: i for i, t in enumerate(tabs)}
    b = np.linalg.cholesky(gram(max(corners)+1)[np.ix_(corners, corners)])
    axes = np.einsum("ij,jab->iab", b, spin[:r])
    terminal = np.array([np.kron(np.eye(d), axes[corners.index(t[-1])]) for t in tabs])
    data = np.zeros((len(tabs), d*d, d*d), complex)
    data[0] = np.eye(d*d)

    def edge(v, i):
        out = np.zeros_like(v)
        minus = (spin[i+1]-spin[i])/sqrt(2)
        plus = (spin[i+1]+spin[i])/sqrt(2)
        for j, t in enumerate(tabs):
            a, b, c = pair_scalars(2*t[i], 2*t[i+1])
            k = indices[t[:i]+(t[i+1], t[i])+t[i+2:]]
            out[j] = np.kron(a*minus+b*plus, np.eye(d)) @ v[j]
            out[j] += np.kron(c*minus, np.eye(d)) @ v[k]
        return out

    for i in reversed(range(r)):
        for k in range(i, r-1):
            data = edge(data, k)
        data = terminal @ data
        for k in reversed(range(i, r-1)):
            data = edge(data, k)
    return np.einsum("iaib->ab", data[0].reshape(d, d, d, d))/d


def grouped_sweep(p, gap):
    """Sweep residue classes once and record the output in orthogonal public slots."""
    b = np.linalg.cholesky(gram(p))
    rem, public = np.eye(p), []
    for j in range(min(p, gap)):
        rows = b[j::gap]
        values, u = np.linalg.eigh(rows @ rows.T)
        q = ((u/np.sqrt(values)) @ u.T) @ rows
        piece = rem @ q.T
        rem = rem-piece @ q
        public.append(-piece)
    return rem, np.hstack(public)


def amplified_frames(p, gap):
    """Build a public target with equal angles and test all rotation rounds."""
    rem, s = grouped_sweep(p, gap)
    low = np.linalg.svd(s, compute_uv=False)[-1]
    rounds = max(1, ceil(pi/(4*asin(min(1., low)))-0.5))
    amplitude = sin(pi/(4*rounds+2))
    v = amplitude*np.linalg.solve(s @ s.T, s)
    z, u = np.linalg.eigh(np.eye(p)-v @ v.T)
    if min(z) < -1.e-10:
        raise ArithmeticError("amplitude exceeds smallest singular value")
    target = np.hstack([np.zeros((p, p)), v, u*np.sqrt(np.maximum(z, 0))])
    start = np.hstack([rem, s, np.zeros((p, p))])
    result = start
    for _ in range(rounds):
        reflected = result-2*(result @ target.T) @ target
        result = 2*(reflected @ start.T) @ start-reflected
    return low, rounds, target, result
