"""Balanced two-channel witness and direct Pieri encoders on permutations.

Dense small checks use ordinary Young matrices. The circuit argument
uses hook transforms and strip streams instead of dense synthesis.
"""
from functools import lru_cache
from itertools import permutations
from math import comb, factorial, sqrt

import numpy as np

from . import square_recoupling as sr
from .merge_telescope import _embedding, sign


def row(n):
    return (n,) if n else ()


def hard_pair(n):
    if n < 3:
        raise ValueError("the two hooks require n >= 3")
    return (3,)+(1,)*(n-3), (2,)+(1,)*(n-2)


def arrow(r, s, kappa, m):
    """Classical positive-entry RSK square at the two row margins."""
    z = m-sum(r)-sum(s)+sum(kappa)
    n = max(len(r), len(s))+1
    x, y, old = [a+(0,)*(n-len(a)) for a in (r, s, kappa)]
    t = [max(x[0], y[0])+z]
    for j in range(1, n):
        t.append(max(x[j], y[j])+min(x[j-1], y[j-1])-old[j-1])
    return tuple(a for a in t if a)


@lru_cache(None)
def _induce(old, parent, mask):
    a = sum(parent)
    k = len(mask)
    shuffle = tuple(i for i in range(a) if i not in mask)+mask
    scale = sqrt(sr.dim(parent)/(comb(a, k)*sr.dim(old)))
    return scale*sr.action((), parent, shuffle) @ _embedding(old, row(k), parent)


def incoming(w, r, s, old):
    """Carrier matrix from the upper-left partial bijection and uniform completion."""
    m, a, c, x = len(w), sum(r), sum(s), sum(old)
    residual = tuple(i for i in w[:a] if i < c)
    if len(residual) != x:
        return np.zeros((sr.dim(s), sr.dim(r)))
    r_mask = tuple(j for j in range(a) if w[j] >= c)
    s_mask = tuple(i for i in range(c) if i not in residual)
    pi = tuple(sorted(residual).index(i) for i in residual)
    h, k, z = m-c, m-a, m-a-c+x
    scale = sqrt(sr.density(old)*factorial(z)/(factorial(h)*factorial(k)))
    return (scale*_induce(old, s, s_mask) @ sr.action((), old, pi)
            @ _induce(old, r, r_mask).T)


def outgoing(w, r, s, t):
    """Full ordinary Young transform evaluated on the two extended tableaux."""
    left = _embedding(s, row(len(w)-sum(s)), t)
    right = _embedding(r, row(len(w)-sum(r)), t)
    return sqrt(sr.density(t))*left.T @ sr.action((), t, w) @ right


def encoders(m, r, s):
    """Return physical incoming and destination isometries on the same labels."""
    keys = r, s, row(m-sum(s)), row(m-sum(r))
    inputs, outputs, x = sr.kernel(*keys)
    permutation = np.zeros_like(x)
    for j, inp in enumerate(inputs):
        t = arrow(r, s, inp.kappa, m)
        i = outputs.index(sr.Output(t, 0, 0))
        permutation[i, j] = sign(t)*sign(r)*sign(s)*sign(inp.kappa)
    src, dst = [], []
    for w in permutations(range(m)):
        src.append([incoming(w, r, s, inp.kappa) for inp in inputs])
        dst.append([outgoing(w, r, s, out.t) for out in outputs])
    return np.reshape(src, (factorial(m), -1)), np.reshape(dst, (factorial(m), -1)), x, permutation


def hook_character(cycles, j):
    """Coefficient of x^j in the exterior generating polynomial."""
    coefficients = [1]+[0]*j
    for k in cycles:
        for i in range(j, k-1, -1):
            coefficients[i] -= (-1)**k*coefficients[i-k]
    for i in range(1, j+1):
        coefficients[i] -= coefficients[i-1]
    return coefficients[-1]


def witness_characters(n, cycles):
    """Raw characters at the two totals, by one induction from a hook."""
    first = hook_character(cycles, n-2)
    other = hook_character(cycles, n-1)
    reduced = list(cycles)
    fixed = reduced.count(1)
    induced = 0
    if fixed:
        reduced.remove(1)
        induced = fixed*hook_character(reduced, n-2)
    return first, induced-first-other
