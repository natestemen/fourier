"""Separate the nilpotent logarithms from the determinant generator."""
import numpy as np

from . import merge_product as mp, merge_determinant as md


def split_generator(a, b, s):
    """Compact evaluation of the skew logarithm and the telescoped residual."""
    k = sum(a)
    labels = md.channels(a, b)
    holes = np.array([k-sum(v) for v in labels])
    one = mp.transfer(a, b, s)
    d = np.where(holes[:, None] == holes[None, :]+1, -one, 0.)
    first = np.ones_like(d)
    for i, j in zip(*np.nonzero(d), strict=True):
        x, = mp.cells(labels[j], labels[i])
        first[i, j] = 1+s*s*(holes[j]+1-x)/k
    r = s*s/k
    log = np.zeros_like(d)
    residual = np.zeros_like(d)
    power = np.eye(len(labels))
    for m in range(1, min(a[0], b[0])+1):
        scalar = (-1)**m*(s**3/k)**(m-1)/m
        power = d @ power
        log += scalar*power
        delta = np.zeros_like(d)
        prefix = np.eye(len(labels))
        for u in range(m):
            # A prefix of u deletions cannot end with fewer than u holes.
            # At full width the extrapolated denominator can vanish there.
            low = np.where(holes[None, :] >= u, first-u*r, 1.)
            high = first+(m-u-1)*r
            step = d*first**2/(low*high)
            change = d*first*r*(u/(low*high)-(m-u-1)/(first*high))
            delta = step @ delta + change @ prefix
            prefix = d @ prefix
        residual += scalar*delta
    return d, log-log.T, residual-residual.T
