"""Finite two-square lift with a full old prefix and an empty first hit table."""

from collections import defaultdict
from functools import lru_cache
from math import factorial, prod

import numpy as np

from .collective_reset import _closed, _margins
from .color_kernel import dim
from .fused_frontier import _initial
from .joint_seed import _reversed, direct
from .open_window import evolve
from .pieri_stream import transpose


def schur(shape, d):
    cells = [(i, j) for i, w in enumerate(shape) for j in range(w)]
    return dim(shape)*prod(d+j-i for i, j in cells)//factorial(len(cells))


@lru_cache(maxsize=16)
def lift(t, p):
    """R indexed by the old t×2t block, outgoing L and incoming L."""
    q = (t,)*t
    system = defaultdict(lambda: np.zeros((1 << (p*t), 1 << (p*t))))
    projectors = defaultdict(lambda: np.zeros((1 << (p*t), 1 << (p*t))))
    margins = {_margins(x, p, t) for x in range(1 << (p*t))}
    for v, h in margins:
        masks, labels, closed = _closed(v[::-1], h[::-1])
        reverse = [int(f'{x:0{p*t}b}'[::-1], 2) for x in masks]
        start = sorted(_initial(v, h, q, q, True))
        end, grid = evolve(start, v, t, 0)
        for label, row in zip(labels, closed, strict=True):
            xi = label[t]
            if xi and xi[0] > t:
                continue
            projectors[xi][np.ix_(reverse, reverse)] += np.outer(row, row)
            vpath = _reversed(label[t:][::-1], t, t)
            hpath = _reversed(label[:t+1], t, t)
            i = start.index((vpath[::-1]+hpath[1:], 0))
            for (path, _), weight in zip(end, grid[:, i], strict=True):
                if abs(weight) < 1e-13:
                    continue
                for word, amp in direct(path[t:][::-1], path[:t+1]).items():
                    old = word % (1 << (2*t*t))
                    rest = word >> (2*t*t)
                    left = sum(((rest >> (j*2*t)) % (1 << t)) << (j*t) for j in range(p))
                    if left.bit_count()+old.bit_count() != word.bit_count():
                        continue  # Other first-hit tables cancel in the full sum.
                    system[old][left, reverse] += amp*weight*row
    masks = sorted(system)
    return masks, np.array([system[x] for x in masks]), dict(projectors)


def tracial_vector(t):
    """Trace over one complete test copy to recover the normalized a_xi."""
    masks, r, sectors = lift(t, t)
    vectors = {}
    for xi, projector in sectors.items():
        vectors[xi] = np.einsum('ijk,kj->i', r, projector)/schur(transpose(xi), t)
    a = sum(schur(xi, t)*vec for xi, vec in vectors.items())
    return masks, a, vectors


def reversed_inverse(angle, phase, torus):
    """Rotation-chart coordinates for J g† J in lex order."""
    diagonal = -torus[::-1]
    permuted = -phase[::-1, ::-1].T
    return angle[::-1, ::-1].T, permuted + diagonal[None, :] - diagonal[:, None], diagonal
