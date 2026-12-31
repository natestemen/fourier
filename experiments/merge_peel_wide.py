"""Dense checks of the final twirl, induced carrier seed and angular mask transfer."""

from itertools import combinations, permutations
from math import factorial, sqrt

import numpy as np

from . import merge_angular as ma, square_recoupling as sr
from .frame_algebraic import masks
from .merge_pulse_bound import _induce
from .merge_telescope import _embedding


def twirl(shape, seed=15):
    """Perturb a physical peel on one type and average over both relabelings."""
    n = sum(shape)
    full = tuple(permutations(range(n)))
    partial = ma.labels(n, n-shape[0])
    full_ids = {g: i for i, g in enumerate(full)}
    partial_ids = {x: i for i, x in enumerate(partial)}
    src = sqrt(sr.density(shape))*np.stack([sr.action((), shape, g).ravel() for g in full])
    dst = ma.carrier(n, shape[1:], shape, shape)
    ideal = dst @ src.T
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(ideal.shape) + 1j*rng.standard_normal(ideal.shape)
    coarse = .98*ideal + .02*noise/np.linalg.norm(noise)
    avg = np.zeros_like(ideal)
    for left in full:
        for right in full:
            inv = np.argsort(right)
            cols = [full_ids[tuple(left[g[i]] for i in inv)] for g in full]
            rows = [partial_ids[tuple(sorted((left[a], right[b]) for a, b in x))]
                    for x in partial]
            avg += coarse.real[np.ix_(rows, cols)]
    small = dst.T @ avg @ src / len(full)**2
    return small, (dst.T @ coarse.real @ src).trace()/src.shape[1]


def induced_seed(shape):
    """Apply J^T at the fixed last-position mask to every lower tableau."""
    tail = shape[1:]
    actual = _induce(tail, shape, tuple(range(shape[0])))
    top = (1,)*shape[0]
    ids = [sr.words((), shape).index(top+tuple(i+1 for i in w))
           for w in sr.words((), tail)]
    return actual, np.eye(sr.dim(shape))[:, ids]


def active_index(old, parent, seed):
    """Recover the internal seed and residual angular index by a physical split."""
    n, k = sum(old), sum(parent)
    h = k-n
    suffix = _embedding(old, (h,) if h else (), parent)
    out = {}
    for active in combinations(range(k), n):
        holes = tuple(j for j in range(k) if j not in active)
        matrix = np.zeros((sr.dim(old),)*2)
        for g in permutations(range(n)):
            for perm in permutations(holes):
                w = tuple(active[i] for i in g) + perm
                amp = sr.action((), parent, w)[seed] @ suffix[:, 0]
                matrix += sr.action((), old, g)*amp
        out[active] = matrix*sqrt(sr.density(old)*sr.density(parent)/factorial(h))
    return out


def join(k, old, left, right):
    """Undo the final occupied Fourier map on the two recovered indices."""
    result = []
    for x in ma.labels(k, sum(old)):
        u, v = masks(x)
        perm = dict((j, i) for i, j in x)
        g = tuple(u.index(perm[j]) for j in v)
        result.append(left[u][:, 0] @ sr.action((), old, g) @ right[v][:, 0])
    return np.array(result)*sqrt(sr.density(old))


def partial_reset(shape):
    """The physical tails after undoing the mask and residual permutations."""
    k, a = sum(shape), shape[0]
    tail = shape[1:]
    t = sum(tail)
    _, z = induced_seed(shape)
    choices = tuple(combinations(range(k), a))
    j = np.stack([_induce(tail, shape, holes).T for holes in choices])
    scale = sqrt(sr.density(tail)/sr.dim(shape))
    expected = np.stack([z @ block for block in j])/sqrt(len(j)*factorial(t))
    for holes, block in zip(choices, j, strict=True):
        mask = tuple(i for i in range(k) if i not in holes)
        undo_m = sr.action((), shape, holes+mask).T
        for w in permutations(range(t)):
            undo_w = sr.action((), shape, tuple(range(a))+tuple(i+a for i in w)).T
            op = scale*undo_w @ undo_m @ block.T @ sr.action((), tail, w)
            yield op @ j, expected


def rectangular_connection(alpha, beta, b):
    """Direct rank QR derivative and the comparison formula in §10, in b."""
    from math import prod
    from . import merge_product as mp

    labels = sorted(mp.md.channels(alpha, beta), key=sum)
    r, c = sum(alpha), sum(beta)

    def f(nu):
        j = sum(nu)
        z = b+c-j
        cn = prod((z+1-x)/(z-x) for x in mp.cells(nu, ()))
        g = prod(z-x for a in (alpha, beta) for x in mp.cells(a, nu))
        return sqrt(mp.falling(b, r-j)*mp.falling(z, c-j)*cn/g)

    mat = np.zeros((len(labels),)*2)
    pred = mat.copy()
    ranks = np.array(list(map(sum, labels)))
    for i, lam in enumerate(labels):
        for t, nu in enumerate(labels):
            if not mp.nested(lam, nu):
                continue
            j = sum(nu)
            z, u = b+c-j, b-r+j
            m = j-sum(lam)
            factor = mp.deletion(nu, lam, alpha, beta)
            mat[t, i] = factor*sqrt(mp.falling(j, m)/mp.falling(u, m))
            if m:
                denom = prod((z+m-x)*(z+1-x) for x in mp.cells(nu, lam))
                pred[i, t] = ((-1)**(m+1)*factorial(m-1)*factor*f(nu)/f(lam)
                              * sqrt(mp.falling(j, m)*mp.falling(u, m))/(2*denom))
    v, tri = np.linalg.qr(mat)
    v *= np.sign(np.diag(tri))
    d = [-.5*sum(1/(b-r+x+1) for x in range(k)) for k in ranks]
    return (v.T @ np.diag(d) @ v)*np.sign(ranks[:, None]-ranks), pred-pred.T


def nested_widths(r, l, h, b):
    """Two physical rectangular degree polars, the second at fixed holes."""
    from math import prod
    from scipy.linalg import polar
    names = [tuple(zip(rows, cols, strict=True)) for j in range(r+1)
             for rows in combinations(range(r), j) for cols in permutations(range(l+h), j)]

    def fixed(x):
        return tuple((i, j) for i, j in x if j >= l)

    def unitary(condition):
        z = np.zeros((len(names),)*2)
        for i, x in enumerate(names):
            for j, y in enumerate(names):
                if set(x) <= set(y) and (not condition or fixed(x) == fixed(y)):
                    z[j, i] = 1/sqrt(prod(b-r+a+1 for a in range(len(x), len(y))))
        v = np.zeros_like(z)
        for k in range(r+1):
            idx = [i for i, x in enumerate(names) if len(x) == k]
            col = z[:, idx]
            v[:, idx] = polar(col-v @ (v.T @ col))[0]
        return v

    rank = np.array([len(x) for x in names])
    active = np.array([len(x)-len(fixed(x)) for x in names])
    return names, rank, active, unitary(False), unitary(True)


def incoming_frames(eta, rho, h, b):
    """The two angular frames in (8) and at infinity, in one orbit basis."""
    r, l = sum(eta), sum(rho)
    n = l+h+b
    a = n-r
    alpha = (a,)+eta
    lam = (b,)+rho
    left, right = [induced_seed(t)[1] for t in (alpha, lam)]
    right = _embedding(lam, (h,) if h else (), alpha) @ right
    names, rank, active, va, vb = nested_widths(r, l, h, b)
    finite, limit = [], []
    for x in names:
        pi = {b+j: a+i for i, j in x}
        unused = iter(sorted(set(range(n))-set(pi.values()), reverse=True))
        g = tuple(pi[t] if t in pi else next(unused) for t in range(n))
        volume = factorial(a)*factorial(b)/factorial(b-r+len(x))
        finite.append((sqrt(volume*sr.density(alpha))*left.T
                       @ sr.action((), alpha, g) @ right).ravel())
        lower = {j: i for i, j in x if j < l}
        if len(x) == r and len(lower) == l:
            slots = tuple(sorted(lower.values()))
            holes = tuple(i for i in range(r) if i not in slots)
            w = tuple(slots.index(lower[j]) for j in range(l))
            count = factorial(h)//factorial(h-r+l)
            limit.append((sqrt(sr.density(rho)/count)*_induce(rho, eta, holes)
                          @ sr.action((), rho, w)).ravel())
        else:
            limit.append(np.zeros(sr.dim(eta)*sr.dim(rho)))
    pa = va[:, rank == r]
    pb = vb[:, active == l]
    return pa @ pa.T, pb @ pb.T, np.stack(finite), np.stack(limit)
