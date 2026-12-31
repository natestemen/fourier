"""Dense tests of Jucys--Murphy operators on tagged singleton matchings.

descent uses the open grid. first_content constructs the operator on all
colored permutations independently, using only the smaller content operator
and relabeling. They should intertwine even when descent is not onto.
"""

from functools import lru_cache
from itertools import permutations, product

import numpy as np

from .fused_frontier import _initial
from .joint_seed import _reversed
from .open_window import complement, evolve


def _trim(path):
    return (path[0],)+tuple(t for s, t in zip(path, path[1:]) if s != t)


@lru_cache(maxsize=32)
def matchings(mu, m):
    return tuple(sorted(tuple(zip(p, c, strict=True)) for p in permutations(range(m))
                        for c in product(range(1+len(set(mu))), repeat=m)))


@lru_cache(maxsize=30)
def descent(mu, m):
    """Input basis path pairs to colored permutations (sorted by V slots)."""
    if not m:
        return [(mu,)], ((),), np.eye(1)
    rates = (1,)*m
    inputs = sorted(_initial(rates, rates, mu, mu, True))
    outputs, U = evolve(inputs, rates, m, 0)
    rows = matchings(mu, m)
    row_map = {r: i for i, r in enumerate(rows)}
    W = np.zeros((len(rows), len(outputs)))
    for index, (path, mask) in enumerate(inputs):
        matched = {i: (j, 0) for i in range(m) for j in range(m) if (mask >> (i*m+j)) & 1}
        free_v = [i for i in reversed(range(m)) if i not in matched]
        free_h = [j for j in reversed(range(m)) if j not in {x for x, _ in matched.values()}]
        if not free_v:
            W[row_map[tuple(matched[i] for i in range(m))]] += U[:, index]
            continue
        a, r = mu[0], len(mu)
        v = _trim(_reversed(path[m::-1], a, r))
        h = _trim(_reversed(path[m:], a, r))
        child_basis, child_rows, C = descent(complement(mu, a, r), len(free_v))
        child_col = child_basis.index(h+v[-2::-1])
        for row, amp in zip(child_rows, C[:, child_col], strict=True):
            if abs(amp) < 1e-15:
                continue
            updated = matched | {i: (free_h[j], c+1) for i, (j, c)
                                 in zip(free_v, row, strict=True)}
            W[row_map[tuple(updated[i] for i in range(m))]] += amp*U[:, index]
    return [p for p, hits in outputs], rows, W


def content(x, y):
    i = next(i for i, v in enumerate(y) if len(x) <= i or x[i] != v)
    return y[i]-i-1


def relabel(rows, i, j, side):
    """Permutation vector for one transposition, e.g. D @ A = A[relabel(...), :]."""
    index = {e: k for k, e in enumerate(rows)}
    out = []
    for row in rows:
        if side == 'V':
            s = list(row)
            s[i], s[j] = s[j], s[i]
        else:
            assert side == 'H'
            s = [({i: j, j: i}.get(k, k), c) for k, c in row]
        out.append(index[tuple(s)])
    return np.array(out)


@lru_cache(maxsize=32)
def first_content(mu, m):
    """Hermitian extension of the first V content for m > 0."""
    rows = matchings(mu, m)
    index = {e: k for k, e in enumerate(rows)}
    X = np.zeros((len(rows), len(rows)))
    if not mu:
        return X
    a, r = mu[0], len(mu)
    child = complement(mu, a, r)
    groups = {tuple((i, j) for i, (j, c) in enumerate(row) if i and not c)
              for row in rows}
    for fixed in groups:
        size = m-len(fixed)
        vs = [i for i in range(m) if i not in dict(fixed)]
        hs = [j for j in range(m) if j not in dict(fixed).values()]
        subrows = matchings(child, size)
        Y = first_content(child, size).copy()
        for i in range(1, size):
            Y[relabel(subrows, 0, i, 'V'), np.arange(len(Y))] += 1
        eig, vecs = np.linalg.eigh(Y)
        # The radical vanishes at the frame boundary. Round off small
        # numerical values before taking a square root there.
        radicand = (a-eig)*(r+eig)
        root = (vecs*np.sqrt(np.where(radicand > 1e-10, radicand, 0))) @ vecs.T
        D, S, P = [], [], []
        for k, row in enumerate(subrows):
            full = {i: (j, 0) for i, j in fixed}
            full.update({i: (hs[j], c+1) for i, (j, c) in zip(vs, row, strict=True)})
            S.append(index[tuple(full[i] for i in range(m))])
            if not row[0][1]:
                P.append(k)
                full[0] = (full[0][0], 0)
                D.append(index[tuple(full[i] for i in range(m))])
        X[np.ix_(D, D)] = Y[np.ix_(P, P)]
        X[np.ix_(D, S)] = root[P, :]
        X[np.ix_(S, D)] = root[:, P]
        X[np.ix_(S, S)] = (a-r)*np.eye(len(Y))-Y
    return X


def jm(mu, m, i, side):
    """Transport X by a relabeling, then add the earlier tail swaps."""
    rows = matchings(mu, m)
    pos = relabel(rows, 0, i, 'V')
    if side == 'H':
        index = {e: k for k, e in enumerate(rows)}
        flip = [index[tuple(x[1] for x in sorted((j, (k, c)) for k, (j, c)
                                                in enumerate(row)))] for row in rows]
        pos = pos[flip]
    J = first_content(mu, m)[np.ix_(pos, pos)]
    for j in range(i):
        J[relabel(rows, i, j, side), np.arange(len(J))] += 1
    return J


def row_transport(mu, rho, frame=None, selected=None):
    """The phase-sensitive polar identity on an entire pivot row.

    Returns the unscaled defect matrix and the corresponding columns
    of the inverse parent grid multiplied by the predicted singular values.
    """
    a, r = frame or (mu[0], len(mu))
    n = sum(mu)-sum(rho)+1
    nu, eta = (complement(t, a, r) for t in (mu, rho))
    initial = sorted(_initial((1,), (1,)*n, rho, mu, True))
    output, U = evolve(initial, (1,), n, 0)
    ci = sorted(_initial((1,), (1,)*n, nu, eta, True))
    co, V = evolve(ci, (1,), n, 0)
    z = np.array([content(p[-1], p[-2]) for p, _ in co])
    Y = (V.T*z) @ V
    defect = np.zeros((len(initial), len(ci)))
    for i, (p, mask) in enumerate(initial):
        rev = _reversed(p[1:], a, r)
        if mask:
            reverse_mask = 1 << (n-mask.bit_length())
            defect[i] = Y[ci.index(((nu,)+rev, reverse_mask))]
        else:
            j = co.index((rev+(eta,), 0))
            defect[i] = np.sqrt((a-z[j])*(r+z[j]))*V[j]
    I, Q, singular = [], [], []
    for i, (p, _) in enumerate(output):
        x = content(mu, p[-2])
        if -r < x < a:
            I.append(i)
            Q.append(ci.index(((nu,)+_reversed(p[:-1], a, r), 0)))
            singular.append(np.sqrt((a-x)*(r+x)))
    assert sorted(Q) == [j for j, (_, mask) in enumerate(ci) if not mask]
    if selected is None:
        return defect[:, Q], U.T[:, I]*singular
    # Scale the block of the two-frame circuit, including |+> projection.
    result = np.zeros_like(U.T)
    for i, j, h in zip(I, Q, singular, strict=True):
        if selected(content(mu, output[i][0][-2])):
            normalized = 2*h/(a+r)
            attenuation = 1/(np.sqrt(2)*normalized)
            assert attenuation <= 1
            result[:, i] = defect[:, j]*(2/(a+r))*attenuation/np.sqrt(2)
    return result, U.T


def _all_v_contents(path, p):
    return np.array([content(path[-i-1], path[-i-2]) for i in range(p)])


def rectangle_transport(mu, rho, p, d, frame=None):
    """Parent patterns with exactly the final d V slots marked."""
    a, r = frame or (mu[0], len(mu))
    b = (a-r)/2
    n = sum(mu)-sum(rho)+p
    nu, eta = (complement(t, a, r) for t in (mu, rho))
    initial = sorted(_initial((1,)*p, (1,)*n, rho, mu, True))
    output, U = evolve(initial, (1,)*p, n, 0)
    ci = sorted(_initial((1,)*p, (1,)*n, nu, eta, True))
    co, V = evolve(ci, (1,)*p, n, 0)
    diag = np.array([np.prod(_all_v_contents(path, d)-b) for path, _ in co])
    direct = (V.T*diag) @ V
    s = p-d
    if s:
        si = sorted(_initial((1,)*s, (1,)*(n-d), nu, eta, True))
        so, R = evolve(si, (1,)*s, n-d, 0)
        z = np.array([_all_v_contents(path, s) for path, _ in so])
        R = R*np.sqrt(np.prod(np.maximum(0, (a-z)*(r+z)), axis=1))[:, None]
    dest, B = [], []
    for i, (path, mask) in enumerate(initial):
        marks = [(k, j) for k in range(p) for j in range(n) if mask >> (k*n+j) & 1]
        if [k for k, j in marks] != list(range(s, p)):
            continue
        child_mask = sum(1 << ((p-1-k)*n+n-1-j) for k, j in marks)
        dest.append(i)
        if s:
            rests = [j for j, (_, bit) in enumerate(ci) if bit == child_mask]
            cols = [si.index((_trim(ci[j][0]), 0)) for j in rests]
            row = so.index((_reversed(_trim(path), a, r), 0))
            B.append(R[row, cols] @ direct[rests])
        else:
            rev = _reversed(path[p:], a, r)
            B.append(direct[ci.index(((nu,)*p+rev, child_mask))])
    I, Q, singular = [], [], []
    for i, (path, _) in enumerate(output):
        if len(path[n]) <= r and path[n][0] <= a:
            x = _all_v_contents(path, p)
            I.append(i)
            Q.append(ci.index((_reversed(path, a, r), 0)))
            singular.append(np.sqrt(np.prod((a-x)*(r+x))))
    block = np.array(B).reshape(len(B), len(ci))[:, Q]
    return block, U.T[np.ix_(dest, I)]*singular
