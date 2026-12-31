"""Dense physical cells and independent endpoint checks for merge-telescope.md.

Through size five all LR copies are unique. The toy gauge therefore uses
complex phases. 'dense' replaces the compact arrow by a general unitary.
"""
from functools import lru_cache
from itertools import permutations
from math import factorial, sqrt

import numpy as np

from .merge_crystal import partition
from .recoupling_tree import _index
from .square_recoupling import Input, Output, _cat, action, density, dim, kernel, subduction


def sign(t):
    return (-1)**sum(i*k for i, k in enumerate(t))


def gauge(axis, a, b, t):
    if not a or not b:
        return 1.
    return np.exp(1j*(.13*sum(a) - .37*len(b) + (.71 + axis)*len(t)))


def _arrow(w, a, c):
    low = tuple(x for x in w if x < c)
    high = tuple(x for x in w if x >= c)
    margins = tuple(map(partition, (w[:a], low, high, w[a:])))
    corners = tuple(partition([x for x in part if (x >= c) == side])
                    for part in (w[:a], w[a:]) for side in (0, 1))
    return margins, Input(*corners, 0, 0, 0, 0), Output(partition(w), 0, 0)


@lru_cache(None)
def blocks(m, a, c, mode):
    """K and X on each margin block. Build signed P by enumerating RSK words."""
    if m > 5:
        raise ValueError("reference assumes multiplicity-free joins")
    result = {}
    rng = np.random.default_rng(153*m + 11*a + c)
    for w in permutations(range(m)):
        key, inp, out = _arrow(w, a, c)
        if key not in result:
            ins, outs, x = kernel(*key)
            if mode == "dense":
                k, _ = np.linalg.qr(rng.normal(size=x.shape) + 1j*rng.normal(size=x.shape))
            else:
                k = np.zeros_like(x, dtype=complex)
            result[key] = ins, outs, x, k
        if mode == "dense":
            continue
        ins, outs, x, k = result[key]
        amp = sign(out.t) * np.prod([sign(t) for t in key + inp[:4]])
        if mode == "phase":
            r, s, h, b = key
            l, u, v, z = inp[:4]
            outgoing = gauge(0, s, h, out.t) * gauge(1, r, b, out.t)
            incoming = (gauge(0, l, u, r) * gauge(0, v, z, b)
                        * gauge(1, l, v, s) * gauge(1, u, z, h))
            amp = amp * outgoing * incoming.conjugate()
        elif mode != "plain":
            raise ValueError(mode)
        k[outs.index(out), ins.index(inp)] = amp
    return result


def _embedding(a, b, t):
    v = np.zeros((dim(t), dim(a)*dim(b)))
    (sub,) = subduction(a, b, t)
    v[_cat((), a, t)] = np.kron(np.eye(dim(a)), sub)
    return v


@lru_cache(None)
def physical(m, a, c, mode):
    """Compute Phi_out^dagger (K X^dagger) Phi_out on physical permutations."""
    if a in (0, m) or c in (0, m):
        return np.eye(factorial(m))
    group = list(permutations(range(m)))
    result = np.zeros((len(group), len(group)), complex)
    for (r, s, h, b), (_, outs, x, k) in blocks(m, a, c, mode).items():
        rows = []
        for t, _, _ in outs:
            left, right = _embedding(s, h, t), _embedding(r, b, t)
            rows.append(sqrt(density(t))*np.stack([
                (left.T @ action((), t, w) @ right).ravel() for w in group
            ], axis=1))
        frame = np.vstack(rows)
        result += frame.T @ np.kron(k @ x.T, np.eye(rows[0].shape[0])) @ frame
    return result


def dense_move(r, s, h, b, inp):
    """Callback for an independent compact sweep in recoupling_tree."""
    a, c, m = sum(r), sum(s), sum(r)+sum(b)
    if a in (0, m) or c in (0, m):
        ins, outs, k = kernel(r, s, h, b)
    else:
        ins, outs, _, k = blocks(m, a, c, "dense")[r, s, h, b]
    return zip(outs, k[:, ins.index(inp)], strict=True)


def endpoint(w, values, positions, mode):
    """Use only the restrictions to the two root edges, without processing cells."""
    root = (0, len(w))
    data = {}
    phase = 1.
    for axis, tree in enumerate((values, positions)):
        shapes = {}
        for node, children in tree.items():
            i, j = node
            sub = [x for x in w if i <= x < j] if axis == 0 else w[i:j]
            t = shapes[node] = partition(sub)
            key = (node, root) if axis == 0 else (root, node)
            data[key] = t, 0, 0
            if children and mode == "phase":
                a, b = children
                phase *= gauge(axis, shapes[a], shapes[b], t)
    t, left = _index(data, values, root, 0)
    _, right = _index(data, positions, root, 1)
    return phase * sign(t) * sqrt(density(t)) * np.array([
        left @ action((), t, v) @ right for v in permutations(range(len(w)))
    ])
