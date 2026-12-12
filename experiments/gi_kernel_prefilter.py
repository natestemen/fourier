"""Bounded independent reference for the elementary-abelian kernel prefilter.

The dense calculation is not the efficient implementation. It uses the regular
action of L, i.e. one orbit of the B-pair translations. Every orbit gives the
same trace/error diagnostic: summing the two orthogonal sign branches uses
only Pi_J, so omitting the sign split here preserves all relevant inner
products (but this routine does not simulate the final A fusion).
"""

from fractions import Fraction
from itertools import permutations, product
from math import ceil, factorial, pi, sin, sqrt

import numpy as np


def _positive(n):
    return type(n) is int and n > 0


def parameters(b, t):
    """Exact resource/trace parameters; no enumeration of the group."""
    if not _positive(b) or b < 2 or not _positive(t):
        raise ValueError("b >= 2 and positive integer t required")
    r = 2 * (b // 2) - 1
    if t <= r:
        raise ValueError("t must exceed the parity subgroup rank")
    q, h = (1 << t) - 1, (1 << (t - r)) - 1
    mass = factorial(b) ** 2 // 2
    p_good = Fraction(1)
    for i in range(r):
        p_good *= 1 - Fraction(1 << i, 1 << t)
    return dict(rank=r, subset_count=q, kernel_count=h, mass=mass,
                effective_mass=Fraction(mass*h, q), full_rank_fraction=p_good)


def _sign(p):
    return sum(p[i] > p[j] for i in range(len(p)) for j in range(i+1, len(p))) % 2


def _group(b):
    perms = list(permutations(range(b)))
    elems = [(x, y) for x in perms for y in perms if _sign(x) == _sign(y)]
    lookup = {g: i for i, g in enumerate(elems)}
    def compose(x, y):
        return tuple(x[k] for k in y)
    def mul(g, h):
        return compose(g[0], h[0]), compose(g[1], h[1])
    right = np.array([[lookup[mul(x, g)] for x in elems] for g in elems])
    ident = tuple(range(b))
    flips = []
    for side in (0, 1):
        for j in range(0, b-1, 2):
            p = list(ident)
            p[j], p[j+1] = p[j+1], p[j]
            flips.append((ident, tuple(p)) if side else (tuple(p), ident))
    generators = [mul(u, flips[-1]) for u in flips[:-1]]
    e = [(ident, ident)]
    for gen in generators:
        e += [mul(x, gen) for x in e]
    return right, [lookup[x] for x in e]


def _character_basis(right, e):
    """Construct a real Fourier basis within each right E orbit."""
    size = right.shape[0]
    vecs, chars, seen = [], [], set()
    for x in range(size):
        if x in seen:
            continue
        orbit = [int(right[g, x]) for g in e]
        seen.update(orbit)
        for chi in range(len(e)):
            vec = np.zeros(size)
            for v, y in enumerate(orbit):
                vec[y] = (-1) ** ((chi & v).bit_count() % 2) / sqrt(len(e))
            vecs.append(vec)
            chars.append(chi)
    return np.array(vecs).T, np.array(chars)


def _full_rank(chars, r):
    span = {0}
    for x in chars:
        span |= {int(x) ^ y for y in span}
    return len(span) == 1 << r


def dense_reference(b=3, t=2):
    """Direct stack and Grover iteration on the maximally mixed source."""
    if not _positive(b) or not _positive(t) or b > 3 or t > 5:
        raise ValueError("dense instance guard")
    p = parameters(b, t)
    mass, q, h = p["mass"], p["subset_count"], p["kernel_count"]
    size = mass ** t
    if size > 350 or p["effective_mass"] < 1:
        raise ValueError("dense instance guard or effective mass below one")
    right, e = _group(b)
    assert right.shape == (mass, mass) and len(e) == 1 << p["rank"]
    local_basis, local_chars = _character_basis(right, e)
    basis = np.array([[1.0]])
    for _ in range(t):
        basis = np.kron(basis, local_basis)
    indices = np.array(list(product(range(mass), repeat=t))).T
    labels = local_chars[indices]
    good = np.array([_full_rank(v, p["rank"]) for v in labels.T])
    good_basis = basis[:, good]
    gate = good_basis @ good_basis.T
    eye = np.eye(size)
    ops, stack, projectors = [], [], []
    norm, alpha = sqrt(h), q / mass
    kernel_hits = np.zeros(size, int)
    for mask in range(1, q+1):
        sel = [i for i in range(t) if mask >> i & 1]
        projector = np.zeros((size, size))
        for translation in right:
            out = indices.copy()
            out[sel] = translation[out[sel]]
            rows = np.ravel_multi_index(out, (mass,) * t)
            projector[rows, np.arange(size)] += 1 / mass
        compatible = np.bitwise_xor.reduce(labels[sel], axis=0) == 0
        kernel_hits += compatible & good
        selected = basis[:, compatible & good]
        # Literal selector, allowing |J> only on compatible accepted labels.
        stack.append(projector @ (selected @ selected.T) / norm)
        ops.append(projector @ gate / norm)
        projectors.append(projector)
    frame = sum(projectors)
    actual_stack, predicted = np.vstack(stack), np.vstack(ops)
    gram = actual_stack.T @ actual_stack
    mu = float(p["effective_mass"])
    j = ceil(sqrt(mu))
    d = 2*j + 1
    c = sqrt(mu) * sin(pi / (2*d))
    assert 0 < c <= 1
    values, vectors = np.linalg.eigh(gram)
    # Canonical failure space. All overlaps with formal all-success output
    # are independent of its choice.
    failure = (vectors * np.sqrt(np.maximum(0, 1 - c*c*values))) @ vectors.T
    isometry = np.vstack([c * actual_stack, failure])
    rotated = isometry.copy()
    for _ in range(j):
        rotated[:-size] *= -1
        rotated = 2 * isometry @ (isometry.T @ rotated) - rotated
    formal = np.vstack([np.vstack(projectors) / sqrt(alpha), np.zeros_like(eye)])
    return dict(full_rank_fraction=float(good.mean()),
                compatibility_counts_ok=bool(np.all(kernel_hits == h * good)),
                stack_identity_error=float(np.linalg.norm(actual_stack-predicted)),
                compressed_gram_error=float(np.linalg.norm(gram-gate@frame@gate/h)),
                frame_good_commutator=float(np.linalg.norm(gate@frame-frame@gate)),
                isometry_error=float(np.linalg.norm(isometry.T@isometry-eye)),
                formal_mean_norm2=float(np.linalg.norm(formal, "fro")**2 / size),
                formal_bad_mass=float(np.linalg.norm(formal@(eye-gate), "fro")**2/size),
                error2=float(np.linalg.norm(rotated-formal, "fro")**2 / size),
                success=float(np.linalg.norm(rotated[:-size], "fro")**2 / size),
                good_error2=float(np.linalg.norm((rotated-formal)@gate, "fro")**2/size),
                bad_error2=float(np.linalg.norm((rotated-formal)@(eye-gate), "fro")**2/size),
                good_variance=float(np.linalg.norm(gate@(frame/alpha-eye)@gate, "fro")**2/size),
                frame_variance=float(np.linalg.norm(frame/alpha-eye, "fro")**2/size),
                dimension=size)
