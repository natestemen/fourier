"""Small matrix checks for ordered rotations and recovery of the initial slice.

The rows below are dense. These tests bypass gate synthesis and arithmetic
precision estimation. Colors use the slice order in the batching note.
"""

from math import comb, sqrt

import numpy as np

from .ferrers_hits import visible
from .ferrers_sum import add_row, addable_rows, deletion
from .sign_grid import words
from .streaming_induction import removable_rows, remove_row


def assembly(q, edges):
    """Solve the triangular system for all input columns at once."""
    tag = np.repeat(np.arange(len(edges)-1), np.diff(edges))
    eye = np.eye(len(q))
    gram = q @ q.conj().T
    r = (1 + np.sign(tag[:, None]-tag[None, :]))*gram
    m = eye - 2*q + r
    u = np.linalg.solve(m, 2*(q-r))
    return eye + u - q.conj().T @ (2*eye + u), m


def direct(q, edges):
    """Form each Cayley rotation separately."""
    eye = np.eye(len(q))
    sweep = eye.copy()
    for lo, hi in zip(edges, edges[1:]):
        step = np.zeros_like(q)
        step[lo:hi, :lo] = q[lo:hi, :lo]
        gen = step-step.conj().T
        sweep = np.linalg.solve(eye-gen, (eye+gen) @ sweep)
    return sweep


def half_angle(eigenvalue, b, p):
    """Scalar polynomial of section 3, evaluated without forming its powers."""
    ratio = 1-eigenvalue/b
    first, second = 0., 0.
    for u in reversed(range(p)):
        coeff = comb(2*u, u)/4**u
        integral = np.expm1((.5-u)*np.log1p(1/b))/(1-2*u)
        first = first*ratio+coeff
        second = second*ratio+coeff*integral
    return first*second


def data(hist, dual):
    """Return keys, offsets, raw transfers and starting highest spaces."""
    starts = {}
    if dual:
        size = len(hist)+3
        d, _, edges = deletion(hist, size)
        raw = d.T@d
        for a in addable_rows(hist):
            starts[a-1] = visible(add_row(hist, a))
        keys = np.array(hist+(0,)*(size-len(hist)))-np.arange(size)
    else:
        size = len(hist)
        order = range(size-1, -1, -1)
        sectors = [words(tuple(a-(i == j) for i, a in enumerate(hist))) for j in order]
        edges = np.cumsum([0]+[len(s) for s in sectors])
        basis = [t+(j,) for j, sector in zip(order, sectors) for t in sector]
        index = {t: i for i, t in enumerate(basis)}
        raw = np.zeros((len(index),)*2)
        for s, word in enumerate(basis):
            for z in range(len(word)-1):
                t = word[:z]+(word[-1],)+word[z+1:-1]+(word[z],)
                raw[index[t], s] -= 1.
        for a in removable_rows(hist):
            starts[size-a] = visible(remove_row(hist, a))
        keys = (np.arange(size)-np.array(hist))[::-1]
    return keys, edges, raw, starts


def partial(raw, edges, a, k, *, keys=None, terms=None):
    """Build a common half-angle matrix for all steps past the buffer."""
    q = np.zeros_like(raw)
    for j in range(k+1, len(edges)-1):
        lo, hi = edges[j:j+2]
        idx = np.s_[lo:hi, edges[a]:lo]
        u, s, vt = np.linalg.svd(raw[idx], full_matrices=False)
        if terms is None:
            half = np.where(s > 1.e-8, 1/(np.hypot(s, 1.)+s), 0.)
        else:
            # Use a bounded completion outside the reducing promise.
            # On its true branches no clipping is active.
            b = 6*(keys[a]-keys[j])
            sigma = np.minimum(s, np.sqrt(b))
            half = sigma*half_angle(sigma**2, b, terms)
        q[idx] = (u*half)@vt
    return q


def probe(raw, edges, a, k, state):
    """Unscaled probe after a coherent inverse of the distant steps."""
    leaf = slice(edges[a], edges[k])
    head = slice(edges[k], edges[k+1])
    t = raw[head, leaf]
    out = np.zeros_like(state)
    out[leaf] = t.T@(t@state[leaf])
    out[head] = t@(t.T@state[head])
    return out
