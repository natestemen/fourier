"""Dense finite checks of the reflected three-shear character transform.

The occupation lifts and oscillator eigensystems here enumerate basis
states.  The fast circuit proof uses butterflies and Hermite transforms.
"""
from itertools import combinations
from math import factorial, prod, sqrt

import numpy as np

from .streaming_induction import partitions


def character_matrix(n):
    """Columns of the normalized character table via signed fermion hops."""
    parts = [tuple(p) for p in partitions(n)]
    matrix = np.zeros((len(parts), len(parts)))
    for k, mu in enumerate(parts):
        state = {tuple(range(n)): 1}
        for j in mu:
            output = {}
            for occ, amp in state.items():
                for b in occ:
                    if b+j in occ:
                        continue
                    dest = tuple(sorted((set(occ)-{b}) | {b+j}))
                    sign = (-1)**sum(b < c < b+j for c in occ)
                    output[dest] = output.get(dest, 0) + sign*amp
            state = output
        z = prod(j**mu.count(j)*factorial(mu.count(j)) for j in set(mu))
        for occ, amp in state.items():
            lam = tuple(b-i for i, b in reversed(tuple(enumerate(occ))) if b != i)
            matrix[parts.index(lam), k] = amp/sqrt(z)
    return matrix


def sine_matrix(m):
    sites = np.arange(1, m)
    return np.sqrt(2/m)*np.sin(np.pi*np.outer(sites, sites)/m)


def _axis(op, data, axis):
    return np.moveaxis(np.tensordot(op, data, axes=(1, axis)), 0, axis)


def finite_two(m, levels, correct_diagonal=True):
    """Run the whole n=2 transfer with m-1 sites and truncated oscillators."""
    sea = m//2
    occ = np.array(list(combinations(range(1, m), sea)))
    sine = sine_matrix(m)
    lift = np.linalg.det(sine[occ[:, None, :, None]-1, occ[None, :, None, :]-1])
    eigen = []
    for j in (1, 2):
        diagonal = int(correct_diagonal and j == 2)
        eigen.append((diagonal+2*np.cos(np.pi*j*occ/m).sum(axis=1))/sqrt(2*j))

    # Rewrite the two quadratures in their own spectral bases.
    a = np.diag(np.sqrt(np.arange(1, levels)), 1)
    x, qx = np.linalg.eigh((a+a.T)/sqrt(2))
    qp = (1j**np.arange(levels))[:, None]*qx
    psi = np.zeros((len(occ), levels, levels, 2), complex)
    ideal = np.zeros_like(psi)
    parts = [tuple(p) for p in partitions(2)]
    target = character_matrix(2)
    for i, p in enumerate(parts):
        psi[0, p.count(1), p.count(2), i] = 1
        positions = np.arange(1, sea+1)
        positions[-len(p):] += p[::-1]
        pos, = np.flatnonzero(np.all(occ == positions, axis=1))
        ideal[pos, 0, 0, :] = target[i]

    def add_b(data):
        for j in (1, 2):
            # The two shifts have distinct 2-adic valuations.
            u = np.exp(1j*np.pi*occ.sum(axis=1)/(2*j))[:, None]*lift
            data = _axis(u.conj().T, data, 0)
            data = _axis(qx.T, data, j)
            phase = np.exp(-1j*np.outer(eigen[j-1], x))
            shape = (len(occ), levels, 1, 1) if j == 1 else (len(occ), 1, levels, 1)
            data *= phase.reshape(shape)
            data = _axis(qx, data, j)
            data = _axis(u, data, 0)
        return data

    psi = add_b(psi)
    psi = _axis(lift.T, psi, 0)
    for j in (1, 2):
        psi = _axis(qp.conj().T, psi, j)
    psi *= np.exp(1j*(np.outer(eigen[0], x)[:, :, None, None]
                     + np.outer(eigen[1], x)[:, None, :, None]))
    for j in (1, 2):
        psi = _axis(qp, psi, j)
    psi = add_b(_axis(lift, psi, 0))
    return np.linalg.norm((psi-ideal).reshape(-1, 2), ord=2)
