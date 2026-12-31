"""Direct 31-channel test of the repeated-copy growing-mark prediction.

This example has 101376 paths in its largest skew space. We use sparse
Young swaps for the four-leaf overlap, independently of the KZ recurrences.
"""
from functools import lru_cache
from math import prod, sqrt

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import box_channels as bc, merge_marked as mm, merge_marked_growth as mg
from . import square_recoupling as sr
from .frame_geometric import radial

A = (2, 2, 2)
H = (4, 3, 2)
THETA = (2, 1)
TOTAL = (5, 4, 3, 2, 1)


def _hook(t):
    return prod(x-j+sum(row>j for row in t[i+1:])
                for i, x in enumerate(t) for j in range(x))


def _codes(a, t):
    return np.array([sum((r-1) << (3*i) for i, r in enumerate(rows))
                     for rows in sr.words(a, t)], dtype=np.int64)


def _swap(basis, codes, a, i):
    """Exchange adjacent letters in packed paths, allowing the support to grow."""
    x = (codes >> (3*i)) & 7
    y = (codes >> (3*i+3)) & 7
    base = np.array(a+(0,)*(8-len(a)))
    gap = base[y]-base[x]+x-y+(x == y)
    for j in range(i):
        r = (codes >> (3*j)) & 7
        gap += (r == y).astype(int)-(r == x)
    keep = abs(gap)>1
    moved = codes[keep]+((7*(x[keep]-y[keep])) << (3*i))
    diagonal = basis/gap[:, None]
    extra = basis[keep]*np.sqrt(1-gap[keep].astype(float)**-2)[:, None]
    out, idx = np.unique(np.concatenate((codes, moved)), return_inverse=True)
    result = np.zeros((len(out), basis.shape[1]))
    result[idx[:len(codes)]] = diagonal
    result[idx[len(codes):]] += extra
    return result, out


def _overlaps(a, b, d, t, incoming, outgoing):
    """All repeated-copy entries for a fixed input and output shape."""
    line, = sr.subduction(b, d, A)
    tail = np.zeros(sr.dim(A))
    tail[sr._cat((), b, A)[:sr.dim(d)]] = line[:, 0]
    cols = [np.kron(f[:, 0], y @ tail) for f in incoming for y in outgoing]
    frame = np.array(cols).T
    codes = (_codes(a, H)[:, None]+(_codes(H, t)[None, :] << (3*sum(b)))).ravel()
    rotated, after = frame, codes
    n = sum(b)
    for i in range(n):
        for j in reversed(range(i, n+i)):
            rotated, after = _swap(rotated, after, a, j)
    if n:
        rotated = rotated[np.searchsorted(after, codes)]
    gram = frame.T @ rotated
    u, v = len(incoming), len(outgoing)
    block = gram.reshape(u, v, u, v).transpose(1, 3, 2, 0).reshape(v*v, u*u)
    return block*sqrt((_hook(H)*_hook(A))**2/(_hook(t)*_hook(a)*_hook(b)**2*_hook(d)))


@lru_cache(maxsize=1)
def model():
    labels = []
    for d in bc._inside(3, 2):
        for a in bc._inside(3, 5):
            if sum(a)-sum(d) != 3 or any(x<y for x, y in zip(a, d, strict=True)):
                continue
            b = bc._trim(bc._dual(d, 2))
            t = tuple(2+x for x in a)+b
            incoming = sr.subduction(bc._trim(a), b, H)
            if not incoming:
                continue
            outgoing = sr.subduction(H, A, t)
            assert len(incoming) == len(outgoing)
            labels.append((bc._trim(a), b, bc._trim(d), t, incoming, outgoing))
    cross = np.block([[_overlaps(a, b, d, t, left, right)
                       for a, b, d, _, left, _ in labels]
                      for _, _, _, t, _, right in labels])
    hit, energies, copies = [], [], []
    for a, b, d, t, left, _ in labels:
        for _ in range(len(left)**2):
            if t == TOTAL:
                copies.append(len(hit))
            hit.append(sum(d))
            energies.append(sum(mm.cells(t)))
    return cross, np.array(hit), np.array(energies), copies


def compare(g):
    """Compare spectra insensitive to real choices of LR coordinates."""
    cross, hit, energies, copies = model()
    v = cross.T @ np.diag(energies) @ cross
    actual = cross @ radial(hit, g*v, high=max(120., 8*g*max(abs(energies))**2), order=24)
    block = actual[np.ix_(copies, copies)]
    rect, transfer = mg.transfer(3, 2, TOTAL, g)
    a, d = (3, 2, 1), (2, 1)
    source = np.column_stack([iso[:, 0] for iso in sr.subduction(d, THETA, a)])
    u, _, vh = np.linalg.svd(transfer @ source, full_matrices=False)
    predicted = u @ vh
    ratio = (mm.rectangle_pair(g, 3, 2, rect)/mm.complement(g, 3, 2, d)
             /mg.incoming_ratio(3, 2, a, d, THETA, g))
    gram = predicted.T @ predicted
    target = ratio**2*np.kron(gram, gram)
    lhs = np.linalg.eigvals(block.T @ block)
    rhs = np.linalg.eigvals(target)
    delta = abs(lhs[:, None]-rhs[None, :])
    match = linear_sum_assignment(delta)
    off = np.delete(actual[:, copies], copies, axis=0)
    return np.linalg.norm(off, 2), delta[match].max(), lhs[match[0]], rhs[match[1]]
