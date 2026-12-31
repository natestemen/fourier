"""Direct lifted operators on the occupied configurations of 3k physical slots."""
from functools import lru_cache
from itertools import permutations

import numpy as np
from scipy.sparse import coo_matrix

from .merge_flow import rooks


@lru_cache(None)
def injection_code(k):
    # A word stores the slot containing each of the k distinct names.
    words = tuple(permutations(range(3*k), k))
    ids = {x: i for i, x in enumerate(words)}
    col_ids = {x: i for i, x in enumerate(rooks(k))}
    lift = np.zeros((len(words), len(col_ids)))
    for i, x in enumerate(words):
        lift[i, col_ids[tuple((v, l) for v, l in enumerate(x) if l < k)]] = 1
    return words, ids, lift/np.linalg.norm(lift, axis=0)


def transfer(k, weights):
    """A sum of partial source-to-reserve transfers with arbitrary record law."""
    words, ids, _ = injection_code(k)
    rows, cols, coeff = [], [], []
    for j, x in enumerate(words):
        for name, i in enumerate(x):
            if i >= k:
                continue
            for r in range(k, 3*k):
                if r not in x:
                    rows.append(ids[x[:name]+(r,)+x[name+1:]])
                    cols.append(j)
                    coeff.append(weights[i]*weights[r % k])
    return coo_matrix((coeff, (rows, cols)), shape=(len(words),)*2).tocsr()


def ordered_star(k, v, family, weights, last=False):
    """Weighted JM swap with both endpoints active, or all source positions."""
    words, ids, _ = injection_code(k)
    rows, cols, coeff = [], [], []
    use = range(k) if last else range(v)
    for j, x in enumerate(words):
        for u in use:
            if u == v or (family != 'A' and (u not in x or v not in x)):
                continue
            y = tuple(v if i == u else u if i == v else i for i in x)
            rows.append(ids[y])
            cols.append(j)
            coeff.append(weights[u % k])
    return coo_matrix((coeff, (rows, cols)), shape=(len(words),)*2).tocsr()


def dense_steps(k, s, length, step):
    """(5) directly on the full reserve space. Use k=2 for this dense version."""
    words, ids, lift = injection_code(k)
    z = np.ones(k)/k
    q = np.array([sum(i >= k for i in x)/k for x in words])
    def fn(a, f):
        eig, mat = np.linalg.eigh(a)
        return (mat*f(eig)) @ mat.T
    def central(family, shift):
        c = np.zeros((len(words),)*2)
        for v in range(3*k if family == 'B' else k):
            p = np.array([v in x or family == 'A' for x in words])
            diff = np.diag(q)-ordered_star(k, v, family, z).toarray()
            c += fn(diff, lambda y: np.log1p(s*s/k/(1+s*s*(y+shift/k))))*p
        return c
    h = (central('A', 0)+central('B', 0)-central('O', 0)-central('O', 1)
         - np.diag(np.log1p(s*s*(q+1/k))))/2
    weighted = np.zeros_like(h)
    for i in range(k):
        # Keeping the erased slot distinguished requires only its source name.
        t = np.zeros_like(h)
        for j, x in enumerate(words):
            if i not in x or sum(v >= k for v in x) < step:
                continue
            for r in range(k, 3*k):
                if r not in x:
                    t[ids[tuple(r if u == i else u for u in x)], j] = 1/k**2
        def multiplier(y):
            a = 1+s*s*(1/k+y)
            return np.sqrt(1+s*s/(k*a))*a/(np.maximum(1/k, a-step*s*s/k)
                                          *(a+(length-step-1)*s*s/k))
        star = ordered_star(k, i, 'O', z, last=True).toarray()
        weighted += t @ fn(np.diag(q)-star, multiplier)
    return (weighted/np.sqrt(2-q)) @ fn(h, np.exp), lift


def direct_generator(k, s):
    _, _, lift = injection_code(k)
    out = np.zeros((len(lift),)*2)
    for m in range(1, k+1):
        power = np.eye(len(out))
        for u in range(m):
            b, _ = dense_steps(k, s, m, u)
            power = b @ power
        out += k*(-1)**m*s**(3*m-3)/m*power
    return out-out.T


def empirical_average(k, r, func):
    """Exact multinomial summation over empirical laws, for small tests."""
    from math import factorial, prod
    def counts(total, left):
        if left == 1:
            yield (total,)
        else:
            for i in range(total+1):
                for tail in counts(total-i, left-1):
                    yield (i,)+tail
    return sum(factorial(r)/prod(map(factorial, ns))/k**r*func(np.array(ns)/r)
               for ns in counts(r, k))


def last_interval(k, start, threshold, bandwidth):
    """One-row QR reference and a right flow cut off near the low-hole end."""
    from scipy.integrate import solve_ivp
    from .merge_product import from_incidence

    def point(s):
        u, xp = from_incidence((k,), (k,), k/s**2)
        return u, (-2*k/s**3)*xp

    holes = np.arange(k, -1, -1)
    gap = np.abs(holes[:, None]-holes[None, :])
    keep = np.minimum.outer(holes, holes) >= threshold
    keep &= gap <= bandwidth
    ident = np.eye(k+1)

    def rhs(s, a):
        return (a.reshape(ident.shape) @ (keep*point(s)[1])).ravel()

    solution = solve_ivp(rhs, (start, 1.), ident.ravel(), method="DOP853",
                         rtol=2e-12, atol=2e-14)
    assert solution.success
    short = solution.y[:, -1].reshape(ident.shape)
    return point(1.)[0], point(start)[0], short, holes
