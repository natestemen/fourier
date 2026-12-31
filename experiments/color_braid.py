"""A first-site trace witness for a two-site Fock dilation of the square filters."""

from itertools import permutations, product
from math import factorial, sqrt

import numpy as np

from .color_kernel import action, dim, identity_section
from .color_polar import stairs


def first_site_traces():
    """Direct kernel restricted to the two copies of beta=(2,2)."""
    mu, peak = stairs(3, 1), stairs(4, 1)
    beta = (2, 2)
    h = np.zeros(24)
    proj = np.zeros((24, 24))
    for g in permutations(range(4)):
        skew = action(mu, peak, g)
        h += skew[:, 0]
        proj += skew*np.trace(action((), beta, g))
    h /= np.linalg.norm(h)
    proj *= dim(beta)/factorial(4)
    assert np.linalg.matrix_rank(proj, tol=1e-11) == 4
    weights = np.zeros(5)
    for colors, block in identity_section(mu, peak).items():
        v = proj @ block @ h
        weights[colors.count(0)] += factorial(4)*(v @ v)/dim(beta)
    return weights


def trace_gap():
    return (4/5-sqrt(3/5))/14


# One site has basis vacuum, up, down, pair.
PARTICLES = (0, 1, 1, 2)
BASIS = tuple(w for w in product(range(4), repeat=4)
              if sum(PARTICLES[i] for i in w) == 4)
INDEX = {w: i for i, w in enumerate(BASIS)}


def _random_unitary(n, rng):
    w = rng.normal(size=(n, n))+1j*rng.normal(size=(n, n))
    return np.linalg.qr(w)[0]


def pair_unitary(distance, phase, rng=None):
    """Random equivariant completion, or the one-sided real completion if rng=None."""
    p = 2/(2*distance+1)
    a, b = sqrt(1-p)*np.exp(1j*phase), sqrt(p)
    eye = np.eye(16)
    S = (eye[:, 6]-eye[:, 9])/sqrt(2)
    singlets = np.column_stack((S, eye[:, 12], eye[:, 3]))
    U = np.eye(16, dtype=complex)
    R = np.array([[a, -b, 0], [b, a.conjugate(), 0], [0, 0, 1]], dtype=complex)
    if rng is not None:
        A, B = np.eye(3, dtype=complex), np.eye(3, dtype=complex)
        A[1:, 1:] = _random_unitary(2, rng)
        B[1:, 1:] = _random_unitary(2, rng)
        R = A @ R @ B
        for other in (0, 3):
            W = _random_unitary(2, rng)
            for spin in (1, 2):
                idx = (4*spin+other, 4*other+spin)
                U[np.ix_(idx, idx)] = W
    return U+singlets @ (R-np.eye(3)) @ singlets.T


def _act(state, i, j, gate):
    out = np.zeros_like(state)
    for w in BASIS:
        gap = sum(PARTICLES[x] for x in w[i+1:j])
        col = gate[:, 4*w[i]+w[j]]
        for u in np.flatnonzero(abs(col) > 1e-15):
            x, y = divmod(int(u), 4)
            row = list(w)
            row[i], row[j] = x, y
            # Swap j next to i, apply the gate, then restore the intermediate sites.
            sign = (-1)**(gap*(PARTICLES[y]+PARTICLES[w[j]]))
            out[INDEX[tuple(row)]] += sign*col[u]*state[INDEX[w]]
    return out


def _singlet_input():
    coeffs = []
    for w in BASIS:
        spin = np.array([[0., 0., 0., 0.], [0., 0., 1., 0.],
                         [0., -1., 0., 0.], [0., 0., 0., 0.]])
        a, b, c, d = w
        coeffs.append((spin[a, b]*spin[c, d], spin[a, c]*spin[b, d]))
    return np.linalg.qr(np.array(coeffs, dtype=complex))[0]


def star_test(seed=None):
    """Star first, remaining crossings last, with independent two-site gates."""
    rng = np.random.default_rng(seed) if seed is not None else None
    X = _singlet_input()
    single = [PARTICLES[w[0]] == 1 for w in BASIS]
    through = [all(PARTICLES[x] == 1 for x in w) for w in BASIS]
    for i, j in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)):
        phase = rng.uniform(-np.pi, np.pi) if rng else 0.
        if (i, j) == (0, 2):
            a = sqrt(3/5)*np.exp(1j*phase)
        U = pair_unitary(j-i, phase, rng)
        X = _act(X, i, j, U)
        if (i, j) == (0, 3):
            first = np.linalg.norm(X[single])**2
            all_four = np.linalg.norm(X[through])**2
    np.testing.assert_allclose(X.conj().T @ X, np.eye(2), atol=2e-14, rtol=0)
    return first, all_four, np.linalg.norm(X[single])**2, a
