"""Dense verification of a common collective rotation and two cut projections.

The tag and all word colors are zero based. Display rows are one based.
Only small instances fit. These arrays do not estimate circuit cost.
"""
from math import sqrt

import numpy as np

from .ferrers_hits import hybrid_records
from .pieri_stream import transpose
from .sign_grid import hook_dimension, sign, words
from .streaming_induction import add_row, addable_rows, partitions, tableaux, young_transversal


def deletion(hist, m):
    """All matched-tag deletions. Rows are ordered by slot then residual word."""
    n = sum(hist)+1
    hist = hist + (0,)*(m-len(hist))
    slices = [words(tuple(a+(i == j) for i, a in enumerate(hist))) for j in range(m)]
    boundary = np.cumsum([0]+[len(tapes) for tapes in slices])
    residual = {t: i for i, t in enumerate(words(hist))}
    d = np.zeros((n*len(residual), boundary[-1]))
    for j, tapes in enumerate(slices):
        for k, t in enumerate(tapes):
            for pos, a in enumerate(t):
                if a == j:
                    d[pos*len(residual)+residual[t[:pos]+t[pos+1:]], boundary[j]+k] = 1
    return d, slices, boundary


def rotate(d, boundary, *, fixed=None):
    """Common orthogonal extension, or the tempting endpoint-controlled variant."""
    gram = d.T@d
    w = np.eye(gram.shape[0])
    for j in range(1, len(boundary)-1):
        a, b = boundary[j:j+2]
        if fixed is not None and j <= fixed[0]:
            continue
        u, s, vt = np.linalg.svd(gram[a:b, :a], full_matrices=False)
        if fixed is None:
            angles = np.where(s > 1e-9, np.arctan2(1., s), 0.)
        else:
            r, hist = fixed
            gap = hist[r]-hist[j]+j-r
            angles = s*np.arcsin(1/sqrt(gap))/sqrt(gap-1)
        x, y = vt@w[:a], u.T@w[a:b]
        cos, sin = np.cos(angles)[:, None]-1, np.sin(angles)[:, None]
        w[:a] += vt.T@(cos*x - sin*y)
        w[a:b] += u@(sin*x + cos*y)
    return w


def branches(mu, *, controlled=False):
    """The joint slot/residual map at all successors of the given display prefix."""
    n = sum(mu)+1
    m = 2*n
    hist = transpose(mu)
    d, sectors, boundary = deletion(hist, m)
    common = rotate(d, boundary)
    val, vec = np.linalg.eigh(d@d.T)
    normal = ((vec/np.sqrt(val))@vec.T)@d
    signs = np.kron([(-1)**(n-1-u) for u in range(n)], [sign(t) for t in words(hist)])
    for row in addable_rows(mu):
        sh = add_row(mu, row)
        r = sh[row-1]-1
        start, stop = boundary[r:r+2]
        full_hist = transpose(sh)
        if controlled:
            common = rotate(d, boundary, fixed=(r, full_hist+(0,)*(m-len(full_hist))))
        branch = normal@common[:, start:stop]
        phase = [sign(t)*(-1)**sum(full_hist[r+1:]) for t in sectors[r]]
        yield sh, row, signs[:, None]*branch*phase


def cuts(n, values, positions, *, controlled=False):
    """Return the normalized double cut and the unscaled cut at value n."""
    records = hybrid_records(n)
    index = {z: i for i, z in enumerate(records)}
    hits, last = np.zeros((2, len(index), len(index)))
    for mu in map(tuple, partitions(n-1)):
        a = len(tableaux(mu))
        b = len(words(transpose(mu)))
        w = np.zeros((len(values)*a*len(positions)*b, len(index)))
        singleton = np.zeros((a*len(positions)*b, len(index)))
        for sh, row, branch in branches(mu, controlled=controlled):
            cols = [index[sh, p, t] for p in tableaux(sh) for t in words(transpose(sh))]
            selector = [tableaux(sh).index(p+(row,)) for p in tableaux(mu)]
            branch = branch.reshape(n, b, -1)[list(positions)].reshape(len(positions)*b, -1)
            display = np.vstack([young_transversal(sh, n, v+1).T[selector] for v in values])
            p = hook_dimension(sh)/(n*hook_dimension(mu))
            down = hook_dimension(mu)/hook_dimension(sh)
            w[:, cols] = sqrt(p*down)*np.kron(display, branch)
            singleton[:, cols] = np.kron(np.eye(len(tableaux(sh)))[selector], branch)
        hits += w.T@w
        last += singleton.T@singleton
    return hits, last


def append_last(hist):
    """The opposite orientation. The residual word has histogram hist minus one tag."""
    sectors = [words(tuple(a-(i==j) for i, a in enumerate(hist)))
               for j in range(len(hist))]
    basis = [t+(j,) for j, records in enumerate(sectors) for t in records]
    index = {x: k for k, x in enumerate(basis)}
    # Rotations go from a larger tag to a smaller one by a swap.
    boundary = np.cumsum([0]+[len(s) for s in sectors])
    w = np.eye(len(basis))
    for i in reversed(range(len(hist)-1)):
        a, b = boundary[i:i+2]
        transfer = np.zeros((b-a, len(basis)-b))
        for k, x in enumerate(basis[b:]):
            for p, v in enumerate(x[:-1]):
                if v == i:
                    y = x[:p]+(x[-1],)+x[p+1:-1]+(i,)
                    transfer[index[y]-a, k] += 1
        u, s, vt = np.linalg.svd(transfer, full_matrices=False)
        angles = np.where(s > 1e-9, -np.arctan2(1., s), 0.)
        x, y = vt@w[b:], u.T@w[a:b]
        cos, sin = np.cos(angles)[:, None]-1, np.sin(angles)[:, None]
        w[b:] += vt.T@(cos*x - sin*y)
        w[a:b] += u@(sin*x + cos*y)
    return w[[index[x] for x in words(hist)]], boundary


def expose_edges(n):
    """Two independent ways to expose the actual edge of each permutation column."""
    from .ferrers_hits import hybrid_code

    records = hybrid_records(n)
    index = {z: i for i, z in enumerate(records)}
    small = {z: i for i, z in enumerate(hybrid_records(n-1))}
    code = hybrid_code(n)
    left, right = np.zeros((2, n, n, len(small), code.shape[1]), dtype=code.dtype)
    for mu in map(tuple, partitions(n-1)):
        b = len(words(transpose(mu)))
        tail = [small[mu, p, t] for p in tableaux(mu) for t in words(transpose(mu))]
        for sh, row, branch in branches(mu):
            hist = transpose(sh)
            tapes = words(hist)
            cols = [index[sh, p, t] for p in tableaux(sh) for t in tapes]
            keep = [tableaux(sh).index(p+(row,)) for p in tableaux(mu)]
            r = sh[row-1]-1
            append, bounds = append_last(hist)
            split = append[:, bounds[r]:bounds[r+1]].T
            split *= np.outer([sign(t) for t in words(transpose(mu))],
                              [sign(t)*(-1)**sum(hist[r+1:]) for t in tapes])
            branch = branch.reshape(n, b, -1)
            p = hook_dimension(sh)/(n*hook_dimension(mu))
            data = code[cols]
            for u in range(n):
                moved = [t[:u]+t[u+1:]+(t[u],) for t in tapes]
                phases = [(-1)**t[u+1:].count(t[u]) for t in tapes]
                at_u = split[:, [tapes.index(t) for t in moved]]*phases
                for v in range(n):
                    display = young_transversal(sh, n, v+1).T[keep]
                    left[v, u, tail] += np.kron(display, branch[u])@data
                    right[v, u, tail] += sqrt(p)*np.kron(display, at_u)@data
    return left, right


def expose_words(n):
    """Induction-free exposure in two signed masks at either last endpoint.

    Return arrays indexed by the input side, exposed partner, residual
    mask record and input permutation. For the first side the value is n,
    for the second side the position is n (in one-based conventions).
    """
    from .ferrers_hits import code, records

    data = code(n).toarray()
    index = {z: j for j, z in enumerate(records(n))}
    residual = {z: j for j, z in enumerate(records(n-1))}
    result = np.zeros((2, n, len(residual), data.shape[1]))
    for mu in map(tuple, partitions(n-1)):
        a, b = words(mu), words(transpose(mu))
        out = [residual[mu, r, c] for r in a for c in b]
        d, _, bounds = deletion(mu, 2*n)
        eig, v = np.linalg.eigh(d@d.T)
        positive = ((v/np.sqrt(eig)) @ v.T) @ d @ rotate(d, bounds)
        for sh, row, neg in branches(mu):
            hist = transpose(sh)
            aa, bb = words(sh), words(hist)
            source = data[[index[sh, r, c] for r in aa for c in bb]]
            i, j = row-1, sh[row-1]-1
            ap, left = append_last(sh)
            am, right = append_last(hist)
            pop_a = ap[:, left[i]:left[i+1]].T
            pop_b = am[:, right[j]:right[j+1]].T * np.outer(
                [sign(t) for t in b], [sign(t)*(-1)**sum(hist[j+1:]) for t in bb])
            pos = positive[:, bounds[i]:bounds[i+1]]
            for u in range(n):
                val = pos[u*len(a):(u+1)*len(a)]
                slot = neg[u*len(b):(u+1)*len(b)]
                result[0, u, out] += np.kron(pop_a, slot) @ source
                result[1, u, out] += np.kron(val, pop_b) @ source
    return result
