"""Real frame completion for the square copy alignment in fast-alignment.md.

These are dense reference calculations on axes, not a basis-change oracle.
"""
from math import asin, ceil, pi, sin

import numpy as np

from .square_frame import gram


def _root(matrix, inverse=False):
    values, basis = np.linalg.eigh(matrix)
    if values[0] <= 0:
        raise ValueError("positive definite matrix required")
    return (basis * values**(-0.5 if inverse else 0.5)) @ basis.T


def _completion(frame):
    """Proper orthogonal matrix with the normalized frame in its last columns."""
    p = frame.shape[1]
    r = frame.shape[0]-p
    normalized = frame @ _root(frame.T @ frame, inverse=True)
    t, u = normalized[:r], normalized[r:]
    polar = u @ _root(u.T @ u, inverse=True)
    return np.block([[_root(np.eye(r)-t @ t.T), t], [-polar @ t.T, u]])


def prefix_schedule(p, gap):
    """Return the corner frame, unscaled prefix maps and amplification count."""
    if p < 2 or p % 2 or gap < 1:
        raise ValueError("need even side and positive gap")
    b = np.linalg.cholesky(gram(p))
    dual = np.linalg.inv(b.T)
    partial = [np.zeros((p, p))]
    for j in range(min(p, gap)):
        partial.append(partial[-1] + b[j::gap].T @ dual[j::gap])
    scale = max(np.linalg.norm(x, 2) for x in partial)
    rounds = ceil(pi/(4*asin(0.5/scale)) - 0.5)
    return b, partial, rounds


def local_steps(b, partial, rounds):
    """Yield the active orthonormal rows, local rotation and next full frame."""
    p = len(b)
    gap = len(partial)-1
    amplitude = sin(pi/(4*rounds+2))
    prev = np.vstack((np.zeros((p, p)), np.eye(p)))
    for j, step in enumerate(partial[1:]):
        rows = b[j::gap]
        q = _root(rows @ rows.T, inverse=True) @ rows
        hidden = amplitude * step
        nxt = np.vstack((hidden, _root(np.eye(p)-hidden.T @ hidden)))
        before = np.vstack((q @ prev[:p], prev[p:]))
        after = np.vstack((q @ nxt[:p], nxt[p:]))
        yield q, _completion(after) @ _completion(before).T, nxt
        prev = nxt


def transfer(p, gap):
    """Implement each local step and both reflections on real column vectors."""
    b, partial, rounds = prefix_schedule(p, gap)
    sweep = np.eye(2*p)
    for q, step, _ in local_steps(b, partial, rounds):
        active = np.block([[q, np.zeros_like(q)], [np.zeros((p, p)), np.eye(p)]])
        sweep += active.T @ ((step-np.eye(len(step))) @ (active @ sweep))
    sign = np.diag(np.repeat([1., -1.], p))
    double = sweep @ sign @ sweep.T @ sign
    return np.linalg.matrix_power(double, rounds) @ sweep
