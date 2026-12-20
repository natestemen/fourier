"""Reference linear algebra for the projected corner implementation of the first swap.

The computation tracks Clifford vectors instead of the exponential spin space.
Dense floating point matrices check the proof, not the asymptotic gate bound.
"""
from dataclasses import dataclass
from math import sqrt

import numpy as np

from .square_frame import gram
from .square_spin import corner_law


@dataclass(frozen=True)
class Band:
    indices: np.ndarray
    rows: np.ndarray       # orthonormal rows spanning the corner directions
    dual: np.ndarray       # duals in local coordinates
    probability: float
    scale: float


def corner_bands(p):
    """Merge the top incomplete dyadic shell, preserving comparable weights."""
    if type(p) is not int or p < 2 or p % 2:
        raise ValueError("positive even square side required")
    b = np.linalg.cholesky(gram(p))
    prob = np.array(corner_law(p), float)
    bands = []
    width = 1
    while width <= p:
        stop = 2*width if 4*width-1 <= p else p+1
        indices = np.arange(p+1-stop, p+1-width)
        sub = b[indices]
        lower = np.linalg.cholesky(sub @ sub.T)
        rows = np.linalg.solve(lower, sub)
        dual = np.linalg.inv(lower).T
        mass = prob[indices].sum()
        scale = np.max(np.linalg.norm(dual, axis=1)*mass/prob[indices])
        bands.append(Band(indices, rows, dual, mass, scale))
        width = stop
    return b, bands


def sweep(p, bands):
    """One orthogonal sweep on the p hidden directions with fresh public output."""
    rem = np.eye(p)
    public = []
    for band in bands:
        piece = rem @ band.rows.T
        rem = rem-piece @ band.rows
        public.append(-piece)
    return rem, np.hstack(public)


def transfer(p, threshold=0.49):
    """Return the hidden and public parts of the image and the matching public frame."""
    if not 0 < threshold <= 0.5:
        raise ValueError("threshold must lie in (0,1/2]")
    _, bands = corner_bands(p)
    action, spill = sweep(p, bands)
    rem = np.eye(p)
    chunks = []
    while np.linalg.norm(rem, 2) > threshold:
        chunks.append(rem @ spill)
        rem = rem @ action
    public = np.hstack(chunks)
    # Embed p extra directions and complete a frame with overlap 1/2.
    v = np.linalg.solve(public @ public.T, public)/2
    w = np.linalg.cholesky(np.eye(p)-v @ v.T)
    result = np.hstack((rem, public, np.zeros((p, p))))
    target = np.hstack((np.zeros((p, p)), v, w))
    return result, target, len(chunks)


def normalized_work(p):
    """Proxy for the sum of simulation normalizations times inverse band amplitudes."""
    _, bands = corner_bands(p)
    return sum(band.scale/sqrt(band.probability) for band in bands)


def cut_ranks(matrix, tol=1.e-11):
    """Numerical ranks above all contiguous diagonal cuts."""
    return [np.linalg.matrix_rank(matrix[:j, j:], tol=tol)
            for j in range(1, len(matrix))]
