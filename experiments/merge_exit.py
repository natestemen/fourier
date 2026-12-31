"""Check the separated two-row output in a skew Young representation."""
from fractions import Fraction
from math import comb, prod

import numpy as np
from scipy.sparse import coo_matrix

from .merge_determinant import dimension
from .pieri_stream import skew_weight
from .strip_exchange import _paths


def placement_squared(top, tail):
    """Return the dimension and changed-hook expressions independently."""
    l = sum(tail)
    a, b = top
    cols = [sum(row >= j for row in tail) for j in range(1, max(tail, default=0)+1)]
    factor = prod(Fraction(z-j, z-j+c)
                  for j, c in enumerate(cols, 1) for z in (a+2, b+1))
    return Fraction(dimension(top+tail), comb(a+b+l, l)*dimension(top)*dimension(tail)), factor


def exchange(paths, i):
    """One adjacent Young action on paths after a fixed symmetric prefix."""
    idx = {w: j for j, (w, _) in enumerate(paths)}
    rows, cols, vals = [], [], []
    for j, (w, c) in enumerate(paths):
        a = 1/(c[i+1]-c[i])
        rows.append(j)
        cols.append(j)
        vals.append(a)
        if abs(a) < 1:
            other = w[:i]+(w[i+1], w[i])+w[i+2:]
            rows.append(idx[other])
            cols.append(j)
            vals.append(np.sqrt(1-a*a))
    return coo_matrix((vals, (rows, cols)), shape=(len(paths),)*2).tocsr()


def outgoing(k, h, rho, eta, surplus=0):
    """Express the true X,Y,P carrier on X,P,Y, retaining every active index."""
    l, r = sum(rho), sum(eta)
    a = k-r
    top = k+surplus+h, k-h-l
    paths = _paths((a,), top+rho)
    ids = {w: j for j, (w, _) in enumerate(paths)}
    out = np.zeros((len(paths), dimension(eta)))
    for col, (lower, _) in enumerate(_paths((), eta)):
        y = tuple(t+1 for t in lower)
        for suffix, c in _paths((a,)+eta, top+rho):
            out[ids[y+suffix], col] = skew_weight(c, 1)
    for j in range(k+surplus):
        for i in reversed(range(j, j+r)):
            out = exchange(paths, i) @ out
    return paths, out


def anchor(k, h, rho):
    """Direct disjoint placement after projection, in X,P,Y order."""
    l = sum(rho)
    a = k-l
    top = k+h, k-h-l
    ids = {w: j for j, (w, _) in enumerate(_paths((a,), top+rho))}
    out = np.zeros((len(ids), dimension(rho)))
    for col, (tail, _) in enumerate(_paths((), rho)):
        y = tuple(t+2 for t in tail)
        for p, c in _paths((a,), top):
            out[ids[p+y], col] = skew_weight(c, 1)
    return out


def stable_sort(paths, k, pattern):
    """Compare projected physical routing with its predicted positive factor."""
    def mask(w):
        return tuple(t > 2 for t in w[k:])
    cols = [j for j, (w, _) in enumerate(paths) if mask(w) == pattern]
    target = tuple(sorted(pattern))
    rows = [j for j, (w, _) in enumerate(paths) if mask(w) == target]
    row_id = {paths[j][0]: i for i, j in enumerate(rows)}
    out = np.zeros((len(paths), len(cols)))
    out[cols, np.arange(len(cols))] = 1
    pred = np.zeros((len(rows), len(cols)))
    order = sorted(range(len(pattern)), key=pattern.__getitem__)
    for j, source in enumerate(cols):
        w, c = paths[source]
        v = w[:k]+tuple(w[k+i] for i in order)
        pred[row_id[v], j] = np.sqrt(prod(1-(c[k+i]-c[k+t])**(-2)
            for i in range(len(pattern)) for t in range(i+1, len(pattern))
            if pattern[i] and not pattern[t]))
    current = list(pattern)
    for j in range(len(current)):
        for i in range(len(current)-1):
            if current[i] and not current[i+1]:
                current[i:i+2] = [False, True]
                out = exchange(paths, k+i) @ out
    return out[rows], pred


def high_seed(k, h, l, r):
    """Two-row extra letters coupled to X before the positive P strip."""
    m, a = r-l, k-r
    top = k+h, k-h-l
    bulk = _paths((a,), top)
    ids = {w: j for j, (w, _) in enumerate(bulk)}
    e = np.zeros(len(bulk))
    for w, c in _paths((a, m) if m else (a,), top):
        e[ids[(2,)*m+w]] = skew_weight(c, 1)
    for j in range(k):
        for i in reversed(range(j, j+m)):
            e = exchange(bulk, i) @ e
    return ids, e


def sorted_component(k, h, rho, eta):
    """Project the exact D onto the canonical order and compare to e J."""
    from .merge_pulse_bound import _induce

    paths, true = outgoing(k, h, rho, eta)
    m = sum(eta)-sum(rho)
    ids, e = high_seed(k, h, sum(rho), sum(eta))
    holes_first = _induce(rho, eta, tuple(range(m))).T
    lows = {w: j for j, (w, _) in enumerate(_paths((), rho))}
    ref = np.zeros_like(true)
    for j, (w, _) in enumerate(paths):
        if any(x > 2 for x in w[k:k+m]) or any(x < 3 for x in w[k+m:]):
            true[j] = 0.
        else:
            q = lows[tuple(x-2 for x in w[k+m:])]
            ref[j] = e[ids[w[:k+m]]]*holes_first[q]
    return true, ref


def pair_rotation(r, k, rho):
    """All-pair correction and ideal permutation matrices on the induced space."""
    from itertools import combinations
    from .square_recoupling import action
    masks = list(combinations(range(r), sum(rho)))
    d = dimension(rho)
    shape = (len(masks)*d,)*2
    bits = [np.diag(np.repeat([int(i in mask) for mask in masks], d)) for i in range(r)]
    swaps = {}
    gen = np.zeros(shape)
    for i, j in combinations(range(r), 2):
        mat = np.zeros(shape)
        for q, mask in enumerate(masks):
            dest = tuple(j if v == i else i if v == j else v for v in mask)
            new = tuple(sorted(dest))
            p = masks.index(new)
            block = action((), rho, tuple(new.index(v) for v in dest))
            mat[p*d:(p+1)*d, q*d:(q+1)*d] = block
        swaps[i, j] = mat
        gen += (bits[i]-bits[j]) @ mat/(2*k)
    return masks, bits, swaps, gen


def corrected_overlap(k, h, rho, eta):
    """Compute D, FJ and the corrected map in the full true path coordinates."""
    from scipy.linalg import expm
    from .merge_pulse_bound import _induce

    l, r = sum(rho), sum(eta)
    if k-h-r < max(rho, default=0):
        raise ValueError("the high paths and low diagram are not separated")
    paths, true = outgoing(k, h, rho, eta)
    ids, high = high_seed(k, h, l, r)

    masks, _, _, gen = pair_rotation(r, k, rho)
    induced = np.vstack([_induce(rho, eta, tuple(i for i in range(r) if i not in mask)).T
                         for mask in masks])
    embed = np.zeros((len(paths), len(induced)))
    lows = {w: j for j, (w, _) in enumerate(_paths((), rho))}
    for j, (w, _) in enumerate(paths):
        mask = tuple(i for i in range(r) if w[k+i] > 2)
        if len(mask) != l:
            continue
        upper = w[:k]+tuple(i for i in w[k:] if i <= 2)
        if upper not in ids:
            continue
        q = lows[tuple(w[k+i]-2 for i in mask)]
        embed[j, masks.index(mask)*dimension(rho)+q] = high[ids[upper]]
    return true, embed @ induced, embed @ expm(gen) @ induced


def two_path_repair(k, h):
    """The two simultaneous high-branch reweightings and conditional angles."""
    paths, exact = outgoing(k, h, (1,), (2,))
    _, raw, _ = corrected_overlap(k, h, (1,), (2,))
    high = np.array([w[k] if w[k] <= 2 else w[k+1] for w, _ in paths])
    low_first = np.array([w[k] == 3 for w, _ in paths])
    gap = np.where(high == 1, k+h+1, k-h-1)
    factor = np.sqrt(1+np.where(low_first, 1., -1.)/gap)
    angle_only = raw[:, 0]*factor
    repaired = angle_only/np.sqrt(1-1/gap)
    return ((raw[high == 1]**2).sum(), exact[:, 0], angle_only,
            repaired/np.linalg.norm(repaired))
