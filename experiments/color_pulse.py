"""Small exact-angle rotations on the canonical color histogram sectors.

The generator uses one common last-box contraction and permutation averages.
The residual no-hit conversion is a realigned block swap. These dense
matrices are tests, not gate implementations.
"""

from functools import lru_cache
from itertools import permutations
from math import factorial, pi, sqrt

import numpy as np

from .color_kernel import action, dim, lower, paths
from .joint_seed import _reversed
from .open_window import complement
from .strip_lift import extensions


@lru_cache(maxsize=64)
def pairs(mu, r):
    return tuple((v, h) for peak in sorted({s for s, _ in extensions(mu, r)})
                 for v in paths(mu, peak) for h in paths(mu, peak))


@lru_cache(maxsize=64)
def erase(mu, r):
    """Contract the last common step with its Plancherel coefficient."""
    pos = {b: i for i, b in enumerate(pairs(mu, r-1))}
    A = np.zeros((len(pos), len(pairs(mu, r))))
    for j, (v, h) in enumerate(pairs(mu, r)):
        if v[-2] == h[-2]:
            old, top = v[-2:]
            A[pos[v[:-1], h[:-1]], j] = sqrt(dim(top)/(sum(top)*dim(old)))
    return A


@lru_cache(maxsize=64)
def no_hit(mu, r):
    """Turn the exact unmarked residual sector into child coordinates."""
    a, q, n = mu[0], len(mu), sum(mu)
    child = complement(mu, a, q)
    pos = {b: i for i, b in enumerate(pairs(child, r))}
    B = np.zeros((len(pos), len(pairs(mu, r))))
    if not r:
        return np.ones((1, 1))
    if r > n:
        return B
    swap = tuple(range(r, 2*r))+tuple(range(r))
    for valley in lower(mu, r):
        for old_v in paths(valley, mu):
            for old_h in paths(valley, mu):
                i = pos[_reversed(old_v, a, q), _reversed(old_h, a, q)]
                for j, (v, h) in enumerate(pairs(mu, r)):
                    peak = v[-1]
                    joined = paths(valley, peak)
                    u = action(valley, peak, swap)
                    scale = sqrt(dim(peak)*dim(valley)*factorial(n)**2 /
                                 (dim(mu)**2*factorial(n-r)*factorial(n+r)))
                    B[i, j] = scale*u[joined.index(old_h+v[1:]),
                                      joined.index(old_v+h[1:])]
    return B


def _on_slots(shape, slots, perm):
    full = list(range(sum(shape)))
    for i, j in enumerate(perm):
        full[slots[i]] = slots[j]
    return action((), shape, tuple(full))


@lru_cache(maxsize=64)
def invariant(mu, slots, t, beta, alpha):
    """An orthonormal basis of the two active and shared marked invariants."""
    r = len(slots)-t
    b, h = dim(beta), dim(alpha)
    labels = pairs(mu, r)
    # Start with the common suffix symmetry.
    joint = sum(np.kron(_on_slots(beta, slots[r:], g), _on_slots(alpha, slots[r:], g))
                for g in permutations(range(t)))/factorial(t)
    P = np.kron(joint, np.eye(len(labels)))
    for side in ('V', 'H'):
        A = np.zeros_like(P)
        for g in permutations(range(r)):
            if side == 'V':
                ref = np.kron(_on_slots(beta, slots[:r], g), np.eye(h))
            else:
                ref = np.kron(np.eye(b), _on_slots(alpha, slots[:r], g))
            start = 0
            block = np.zeros((len(labels), len(labels)))
            for peak in sorted({v[-1] for v, _ in labels}):
                R = action(mu, peak, g)
                eye = np.eye(len(R))
                G = np.kron(R, eye) if side == 'V' else np.kron(eye, R)
                block[start:start+len(G), start:start+len(G)] = G
                start += len(G)
            A += np.kron(ref, block)
        P = (A/factorial(r)) @ P
    eig, vectors = np.linalg.eigh(P)
    return vectors[:, eig > .5]


@lru_cache(maxsize=32)
def pulse(mu, slots, beta, alpha):
    """Restricted raising generator and its pi/2 pulse from zero marks."""
    m = len(slots)
    R = [invariant(mu, slots, t, beta, alpha) for t in range(m+1)]
    cuts = np.cumsum([0]+[A.shape[1] for A in R])
    L = np.zeros((cuts[-1], cuts[-1]))
    for t in range(m):
        r = m-t
        A = np.kron(np.eye(dim(beta)*dim(alpha)), erase(mu, r))
        block = r*sqrt(t+1)*(R[t+1].T @ A @ R[t])
        L[cuts[t+1]:cuts[t+2], cuts[t]:cuts[t+1]] = block
    # Diagonalization is only a numerical check of this finite exponential.
    eig, V = np.linalg.eigh(1j*(L-L.T))
    angle = (V*np.exp(-1j*pi/2*eig)) @ V.conj().T
    assert np.max(abs(angle.imag), initial=0) < 1e-12
    rows = [R[t] @ angle.real[cuts[t]:cuts[t+1], :cuts[1]]
            for t in range(m+1)]
    return R[0], L, rows


def histogram(mu, slots, beta, alpha, data):
    """Map invariant input columns to normalized canonical histogram blocks."""
    basis, _, output = pulse(mu, slots, beta, alpha)
    u = basis.T @ data
    assert np.max(abs(data-basis @ u), initial=0) < 1e-12
    if not mu:
        return {(len(slots),): output[-1] @ u}
    result = {}
    child = complement(mu, mu[0], len(mu))
    for t, part in enumerate(output):
        r = len(slots)-t
        if r > sum(mu):
            assert np.max(abs(part @ u), initial=0) < 1e-12
            continue
        converter = np.kron(np.eye(dim(beta)*dim(alpha)), no_hit(mu, r))
        v = converter @ (part @ u)
        assert np.max(abs(converter.T @ v-part @ u), initial=0) < 1e-12
        for z, row in histogram(child, tuple(reversed(slots[:r])), beta, alpha, v).items():
            result[(t,)+z] = row
    return result


def marked_suffix(mu, t, beta, alpha):
    """Factor out a common suffix Bell line, with both carriers reversed."""
    m = sum(beta)
    order = tuple(reversed(range(m)))
    b, a = paths((), beta), paths((), alpha)
    rest = tuple(sorted({(x[t:], y[t:]) for x in b for y in a if x[t] == y[t]}))
    erase_bell = np.zeros((len(rest), len(b)*len(a)))
    for i, x in enumerate(b):
        for j, y in enumerate(a):
            if x[:t+1] == y[:t+1]:
                u = rest.index((x[t:], y[t:]))
                erase_bell[u, i*len(a)+j] = 1/sqrt(dim(x[t]))
    reverse = np.kron(action((), beta, order), action((), alpha, order))
    change = np.kron(erase_bell @ reverse, np.eye(len(pairs(mu, m-t))))
    return rest, change


def suffix_raise(mu, t, beta, alpha):
    """The two local shared steps, omitting the common r sqrt(t+1)."""
    source, F = marked_suffix(mu, t, beta, alpha)
    target, G = marked_suffix(mu, t+1, beta, alpha)
    step = np.zeros((len(target), len(source)))
    for i, (x, y) in enumerate(source):
        if x[1] == y[1]:
            j = target.index((x[1:], y[1:]))
            step[j, i] = sqrt(dim(x[0])/dim(x[1]))
    return F, G, np.kron(step, erase(mu, sum(beta)-t))
