"""Two equality phases for a hidden tableau move and shared overlap arithmetic."""

from collections import defaultdict
from math import comb, fsum, log1p, sqrt

import numpy as np

from .streaming_induction import tableau_contents
from .tableau_reset import pair_sum, sort_schedule


def phases(probability):
    """Same phase on both tests, followed by the conjugate of the overall phase."""
    cosine = 1-0.5/probability
    phase = complex(cosine, sqrt(1-cosine*cosine))
    return phase, (phase-1).conjugate()*sqrt(probability)


def correct(p, q, probability):
    """The first applied phase marks the new membership, the next the old."""
    z, factor = phases(probability)
    eye = np.eye(len(p))
    return factor*((eye+(z-1)*p) @ (eye+(z-1)*q))


def moments(distances, order):
    """One integer table per chunk, reusable at every opposite chunk."""
    groups = defaultdict(lambda: [0]*(order+1))
    for x in distances:
        base = 1 << (x.bit_length()-1)
        factor = 1
        row = groups[base]
        for i in range(order+1):
            row[i] += factor
            factor *= 2*base-1-x
    return dict(groups)


def log_loss(left, right):
    """Approximate -log(probability) without forming cell pairs."""
    terms = []
    for u, a in left.items():
        for v, b in right.items():
            assert len(a) == len(b)
            h = 2*(u+v)-2
            terms.append(-a[0]*b[0]*log1p(-1/(h*h)))
            for r in range(1, len(a)):
                total = sum(comb(r, j)*a[j]*b[r-j] for j in range(r+1))
                # Positive second difference. Combine denominators as integers.
                lo, hi, mid = (h-1)**r, (h+1)**r, h**r
                terms.append(total*((lo+hi)*mid-2*lo*hi)/(r*lo*hi*mid))
    return fsum(terms)


def central_flag(ops, positions, target):
    e, v = np.linalg.eigh(pair_sum(ops, sorted(positions)))
    keep = v[:, abs(e-target) < 1e-8]
    return keep @ keep.T


def phase_reset(word, ops):
    """Only central sum projectors on original wires, then a final relabeling."""
    n = len(word)
    raw = tuple(range(n))
    order = raw
    ct = tableau_contents(word)
    u = np.eye(len(ops[0]), dtype=complex)
    for layer in sort_schedule(word):
        for g in layer:
            mid = g.start+len(g.a)
            prev = order[:mid]
            nxt = order[:g.start]+order[mid:g.end]
            p = central_flag(ops, prev, sum(ct[i] for i in prev))
            q = central_flag(ops, nxt, sum(ct[i] for i in nxt))
            u = correct(p, q, g.probability) @ u
            order = g.swap(order)
    current = list(raw)
    for i, x in enumerate(order):
        for j in reversed(range(i, current.index(x))):
            current[j], current[j+1] = current[j+1], current[j]
            u = ops[j] @ u
    return u
