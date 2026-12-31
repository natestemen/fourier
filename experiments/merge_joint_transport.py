"""Transport small Young carriers from infinite to finite row separation.

The separated paths here are independent of the spin and local-list
realizations of the generators. Dense matrices only serve as a reference.
"""
from functools import lru_cache
from itertools import combinations, product
from math import sqrt

import numpy as np
from scipy.integrate import solve_ivp

from . import merge_exit as ex
from .merge_pulse_bound import _induce
from .pieri_stream import skew_weight
from .strip_exchange import _paths


@lru_cache(None)
def words(r, rho):
    """1 and 2 encode the two long rows. Letters >=3 form a straight tail."""
    l = sum(rho)
    out = []
    for occupied in combinations(range(r), l):
        for low, _ in _paths((), rho):
            for high in product((1, 2), repeat=r-l):
                a, b = iter(low), iter(high)
                out.append(tuple(next(a)+2 if i in occupied else next(b) for i in range(r)))
    return tuple(out)


def gap_inverse(x, h, l, word, i, surplus=0):
    """x=1/k. Analytic even at zero for either kind of adjacent pair."""
    def content(j):
        v = word[j]
        if v <= 2:
            return 1, (h+surplus if v == 1 else -h-l)-word[j+1:].count(v)-v
        return 0, word[:j].count(v)+1-v

    u, c = content(i)
    v, d = content(i+1)
    return x/(v-u+(d-c)*x) if v != u else 1/(d-c)


def matrices(x, h, r, rho, surplus=0):
    """True adjacent action and all symmetrizers for the X run plus one letter."""
    names = words(r, rho)
    n, l = len(names), sum(rho)
    idx = {w: i for i, w in enumerate(names)}
    dtype = np.result_type(x, float)
    swaps = np.zeros((max(0, r-1), n, n), dtype=dtype)
    first = np.zeros((n, n), dtype=dtype)
    for col, w in enumerate(names):
        for i, op in enumerate(swaps):
            a = gap_inverse(x, h, l, w, i, surplus)
            op[col, col] = a
            if abs(a) < 1:
                v = w[:i]+(w[i+1], w[i])+w[i+2:]
                op[idx[v], col] = np.sqrt(1-a*a)
        if w and w[0] == 1:
            u = h+surplus-w[1:].count(1)
            v = -h-l-w[1:].count(2)
            # Bottom X+letter coefficient, after crossing the P strip.
            p = (1+v*x)*(u+r)/((1+(1-r)*x)*(u-v+1))
            loc = [col, idx[(2,)+w[1:]]]
            kernel = np.sqrt([p, 1-p])
            first[np.ix_(loc, loc)] = np.eye(2)-np.outer(kernel, kernel)
    orbit = [first]
    for op in swaps:
        orbit.append(op @ orbit[-1] @ op.T)
    return swaps, np.array(orbit)


def average_velocity(swaps, derivatives, n):
    """Average R'(g) R(g)^T by successive symmetric group cosets."""
    avg = np.zeros((n, n))
    for j in range(1, len(swaps)+1):
        step = avg.copy()
        for i in reversed(range(j)):
            s, ds = swaps[i], derivatives[i]
            step = ds @ s.T + s @ step @ s.T
            avg += step
        avg /= j+1
    return avg


def generators(x, h, r, rho, surplus=0):
    """Cocycle, exact kernel correction, positive operator and its derivative."""
    eps = 1.e-19
    ops, orbit = matrices(x+1j*eps, h, r, rho, surplus)
    hm = np.sum(orbit, axis=0)
    a = average_velocity(ops.real, ops.imag/eps, len(hm))
    h0, dh = hm.real, hm.imag/eps
    cov = dh-(a @ h0 - h0 @ a)
    vals, basis = np.linalg.eigh(h0)
    kernel = basis[:, vals < 1.e-8]
    positive = basis[:, vals >= 1.e-8]
    pinv = (positive/vals[vals >= 1.e-8]) @ positive.T
    off = kernel @ (kernel.T @ cov @ pinv)
    return a, off-off.T, h0, dh


def initial(h, rho, eta, surplus=0):
    """Ordinary induction with the all-down spin frame at x=0."""
    r, l = sum(eta), sum(rho)
    lows = {w: i for i, (w, _) in enumerate(_paths((), rho))}
    rows = []
    for w in words(r, rho):
        holes = tuple(i for i, v in enumerate(w) if v <= 2)
        q = lows[tuple(v-2 for v in w if v > 2)]
        a, b = h+surplus, -h-l
        coeff = 1.
        for i in reversed(holes):
            p = (a+r)/(a-b+1)
            if w[i] == 1:
                coeff *= sqrt(p)
                a -= 1
            else:
                coeff *= sqrt(1-p)
                b -= 1
        rows.append(coeff*_induce(rho, eta, holes)[:, q])
    return np.stack(rows)


def young_target(k, h, rho, eta, surplus=0):
    """Independent positive P-strip preparation and literal k-by-r shuffle."""
    p = k+surplus
    paths, true = ex.outgoing(k, h, rho, eta, surplus)
    ids = {w: i for i, w in enumerate(words(sum(eta), rho))}
    reduced = np.zeros((len(ids), true.shape[1]))
    for (w, contents), row in zip(paths, true, strict=True):
        if w[p:] in ids and max(w[:p]) <= 2:
            reduced[ids[w[p:]]] += skew_weight(contents[:p], 1)*row
    return reduced


def transport(k, h, rho, eta, amplitude=True, surplus=0, cutoff=None):
    """Follow either the exact connection or its finite-time filtered version."""
    from .merge_dressing import correction as filtered
    start = initial(h, rho, eta, surplus)

    def rhs(x, data):
        a, correction, ham, dh = generators(x, h, sum(eta), rho, surplus)
        if cutoff is not None:
            cov = dh-(a @ ham-ham @ a)
            correction = filtered(ham, cov, cutoff, order=2*cutoff)
        op = a+correction if amplitude else a
        return (op @ data.reshape(start.shape)).ravel()

    solution = solve_ivp(rhs, (0., 1./k), start.ravel(), method="DOP853",
                         rtol=5.e-12, atol=1.e-13)
    assert solution.success
    return solution.y[:, -1].reshape(start.shape)



def paired_physical(k, h, rho, left, right):
    """Join two transported axes on actual matching orbits, at the reset indices."""
    from math import factorial
    from . import merge_angular as ma
    from . import square_recoupling as sr
    from .frame_algebraic import falling, representative, rooks
    old = (k-h-sum(rho),)+rho
    total = (k+h,)+old

    def frame(eta):
        r = sum(eta)
        a = k-r
        marked = (a,)+eta
        basis = sr.words((), marked)
        seeds = [basis.index((1,)*a+tuple(1+i for i in w)) for w in sr.words((), eta)]
        # Old order is P,X,Y and the transported frame uses X,P,Y.
        order = tuple(range(a, a+k))+tuple(range(a))+tuple(range(a+k, 2*k))
        vectors = transport(k, h, rho, eta)
        ids = {w: i for i, w in enumerate(words(r, rho))}
        mat = np.zeros((sr.dim(total), len(seeds)))
        for j, (w, contents) in enumerate(_paths((), total)):
            if w[:a] != (1,)*a or max(w[a:a+k]) > 2 or w[a+k:] not in ids:
                continue
            mat[j] = skew_weight(contents[a:a+k], 1)*vectors[ids[w[a+k:]]]
        return marked, seeds, order, mat

    alpha, u, order_l, x = frame(left)
    beta, v, order_r, y = frame(right)
    active = ma.carrier(k, old, alpha, beta).reshape(-1, sr.dim(alpha), sr.dim(beta))
    src = np.zeros((len(rooks(k)), len(u)*len(v)))
    dst = np.zeros_like(src)
    src[[len(w) == sum(old) for w in rooks(k)]] = active[:, u][:, :, v].reshape(len(active), -1)
    for j, mask in enumerate(rooks(k)):
        rep = representative(k, k, mask)
        g = tuple(order_l[rep[q]-1] for q in np.argsort(order_r))
        volume = factorial(k)*falling(k, k-len(mask))
        scale = sqrt(volume*sr.density(total))
        dst[j] = (scale*x.T @ sr.action((), total, g) @ y).ravel()
    return src, dst
