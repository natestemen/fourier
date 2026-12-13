"""Small joint-measurement reference for coherent subset-mask interference.

The sign filter is computed here from the *ordinary* right-regular wreath
representation. The mixed states are ordinary wreath coset states, not
states in the flip-controlled active/passive encoding. This is a finite
reference, not a complexity estimate for implementing the sign filter.
Distinct nonempty masks suffice; they need not form an antichain.
"""

from functools import cache
from math import factorial

import numpy as np

from gi_phase_readout import _inv, _mul, instance


def _validate(m, t, masks, *, dense):
    if type(m) is not int or not 1 <= m <= 3 or type(t) is not int or not 1 <= t <= 6:
        raise ValueError("requires m=1,2,3 and 1<=t<=6")
    if dense and (2*factorial(m)**2)**t > 512:
        raise ValueError("dense tensor guard: dimension cannot exceed 512")
    masks = tuple(masks)
    if not masks or len(masks) > 64 or any(
            type(i) is not int or not 0 < i < 2**t for i in masks):
        raise ValueError("supply valid nonempty bit masks")
    if len(set(masks)) != len(masks):
        raise ValueError("mask list must be free of repetitions")
    return masks


@cache
def _algebra(m):
    group, secrets, tau, hidden = instance(m, 1)
    d = len(group)
    e = group.index((tuple(range(m)), tuple(range(m)), 0))
    lookup = {g: i for i, g in enumerate(group)}
    # R(g) takes |x> to |x g^{-1}>. This gives R(g)R(k)=R(gk).
    right = np.empty((d, d), dtype=int)
    inv = np.empty(d, dtype=int)
    mult = np.empty((d, d), dtype=int)
    for j, g in enumerate(group):
        inv[j] = lookup[_inv(g)]
        right[j] = [lookup[_mul(x, _inv(g))] for x in group]
        mult[j] = [lookup[_mul(g, x)] for x in group]
    c = np.zeros((d, d))
    for h in secrets:
        c[right[h], np.arange(d)] += 1/len(secrets)
    vals, vec = np.linalg.eigh(c)
    signs = np.where(abs(vals) < 1e-10, 0, np.sign(vals))
    bmat = (vec * signs) @ vec.T
    b = bmat[inv, e]
    reconstructed = np.zeros_like(bmat)
    for j, rows in enumerate(right):
        reconstructed[rows, np.arange(d)] += b[j]
    if not np.allclose(reconstructed, bmat):
        raise AssertionError("first-column group coefficients do not reconstruct B")
    # Evaluate every local trace from the *actual* mixed input matrix, not
    # from the predicted delta-function support for an h or e endpoint.
    traces = np.stack([[rho[np.arange(d), rows].sum() for rows in right]
                       for rho in (tau, *hidden)])
    return e, right, mult, b, traces, tau, hidden


def _tensor(part, t):
    out = np.ones((1, 1))
    for _ in range(t):
        out = np.kron(out, part)
    return out


def dense_probabilities(m, t, masks):
    """Build M in computational coordinates, square it, and evaluate Tr(M²rho)."""
    masks = _validate(m, t, masks, dense=True)
    _, right, _, b, _, tau, hidden = _algebra(m)
    d = len(tau)
    dim = d**t
    digits = np.array(np.unravel_index(np.arange(dim), (d,)*t))
    combined = np.zeros((dim, dim))
    for mask in masks:
        for j, coeff in enumerate(b):
            out = digits.copy()
            for i in range(t):
                if mask & (1 << i):
                    out[i] = right[j, digits[i]]
            rows = np.ravel_multi_index(out, (d,)*t)
            combined[rows, np.arange(dim)] += coeff/len(masks)
    effect = combined.conj().T @ combined
    return np.array([np.sum(effect * _tensor(rho,t).T) for rho in (tau, *hidden)])


def contraction_probabilities(m, t, masks):
    """No full tensor matrix. Contract two group terms against all t local traces."""
    masks = _validate(m, t, masks, dense=False)
    e, _, mult, b, traces, _, _ = _algebra(m)
    coeff = np.outer(b, b)
    out = np.zeros(len(traces))
    for i in masks:
        for j in masks:
            factors = np.ones((len(traces), len(b), len(b)))
            for pos in range(t):
                first, second = (i >> pos) & 1, (j >> pos) & 1
                if first and second:
                    factors *= traces[:, mult]
                elif first:
                    factors *= traces[:, :, None]
                elif second:
                    factors *= traces[:, None, :]
                else:
                    factors *= traces[:, e, None, None]
            out += np.sum(factors*coeff, axis=(1,2))
    return out/len(masks)**2
