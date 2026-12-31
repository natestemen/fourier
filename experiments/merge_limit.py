"""Rectangular extremal transfers and the balanced sign spectator.

All matrices below are small dense references. The circuit in merge-limit.md
uses partial matchings, subset averages and dyadic estimates.
"""
from functools import lru_cache
from itertools import permutations
from math import factorial, prod, sqrt

import numpy as np

from . import square_recoupling as sr
from .frame_algebraic import rooks


def _trim(x):
    return tuple(a for a in x if a)


def dim_unitary(p, lam):
    x = lam+(0,)*(p-len(lam))
    return (prod(x[i]-x[j]+j-i for i in range(p) for j in range(i+1, p))
            // prod(j-i for i in range(p) for j in range(i+1, p)))


def density(lam):
    # Reciprocal hook product, without enumerating a large rectangle.
    return 1/prod(x-j+sum(y>j for y in lam[i+1:])
                  for i, x in enumerate(lam) for j in range(x))


def weight(p, m, lam):
    return prod((m-j+i)/(m+p+j-i) for i, x in enumerate(lam) for j in range(x))


def complement(p, m, mu):
    return _trim((m,)*(p-len(mu))+tuple(m-v for v in reversed(mu)))


def add(p, m, lam):
    return tuple(m+v for v in lam)+(m,)*(p-len(lam))


def exchange(p, m, mu, lam):
    """Reverse the last k ordinary letters against k new letters in [T/nu]."""
    k = sum(lam)
    assert k == sum(mu) and max(len(lam),len(mu)) <= p and m >= mu[0]
    nu, t = complement(p, m, mu), add(p, m, lam)
    paths = {v: i for i, v in enumerate(sr.words(nu, t))}
    indices = [paths[tuple(p+1-x for x in reversed(u))+w]
               for u in sr.words((), mu) for w in sr.words((), lam)]
    # Only needed columns of the Young action. Avoid a dense products table.
    v = np.eye(len(paths))[:, indices]
    for h in range(1, 2*k):
        for i in reversed(range(h)):
            v = sr.generators(nu, t)[i] @ v
    return v[indices]


def projected_extreme(p, m, k):
    """Compute all no-match amplitudes by a literal sum of exchange blocks."""
    rows = sr.shapes(k)
    group = tuple(permutations(range(k)))
    data = np.zeros((factorial(k), factorial(k)))
    expected = np.zeros_like(data)
    r = (m,)*p
    off = 0
    for mu in rows:
        d = sr.dim(mu)
        nu = complement(p, m, mu)
        block = data[off:off+d*d].reshape(d, d, len(group))
        for lam in rows:
            t = add(p, m, lam)
            f = sr.dim(lam)
            coeff = sqrt(density(lam)*density(t)*density(nu))/density(r)
            rep = np.stack([sr.action((), lam, w) for w in group], axis=2)
            flip = exchange(p, m, mu, lam).reshape(d, f, d, f)
            block += coeff*np.einsum("uxvy,xyw->vuw", flip, rep)
            if mu == lam:
                expected[off:off+d*d] = sqrt(weight(p, m, lam)*density(lam))*rep.reshape(d*d, -1)
        off += d*d
    return data, expected


def weights(p, k):
    return np.cumprod([1.]+[(k-i)/(p-i) for i in range(k)])


@lru_cache(None)
def subset_rates(lam):
    """Trace fractions for symmetrizing h letters in shape lam."""
    if not lam:
        return np.array([1.])
    k = sum(lam)
    ans = np.zeros(k+1)
    for i, x in enumerate(lam):
        if i+1 == len(lam) or x > lam[i+1]:
            prev = _trim(lam[:i]+(x-1,)+lam[i+1:])
            ans[:-1] += (density(prev)/(k*density(lam)))*subset_rates(prev)
    ans[-1] = float(len(lam)==1)
    return ans


def extension(p, k, h_max):
    """Uniformly weighted deletion block, truncated at h_max."""
    perms = tuple(permutations(range(k)))
    out = np.zeros((len(rooks(k)),len(perms)))
    for i, y in enumerate(rooks(k)):
        h = k-len(y)
        if h <= h_max:
            amp = (-1)**h/sqrt(prod(p-j for j in range(h)))
            for j, w in enumerate(perms):
                if all(w[b]==a for a,b in y):
                    out[i,j] = amp
    return out


def receiver_cap(p, m, k, mu):
    """Unnormalized squared coefficient binomial(k,h)*g_mu."""
    from math import comb
    h = sum(mu)
    return comb(k, h)*prod((m-j+i)/(p+j-i) for i, x in enumerate(mu) for j in range(x))


def total_norm2(p, m, lam):
    return prod((m+p+j-i)/(p+j-i) for i, x in enumerate(lam) for j in range(x))


def shape_weights(p, m, lam):
    """Per-h squared singular values for the stacked subset transform."""
    k = sum(lam)
    mass = {lam: 1.}
    z = np.empty(k+1)
    for h in range(k, -1, -1):
        z[h] = sum(w*receiver_cap(p, m, k, mu) for mu, w in mass.items())
        previous = {}
        for mu, w in mass.items():
            for j, x in enumerate(mu):
                if j+1 == len(mu) or x > mu[j+1]:
                    old = _trim(mu[:j]+(x-1,)+mu[j+1:])
                    previous[old] = previous.get(old, 0.)+w*density(old)/(h*density(mu))
        mass = previous
    return z


def rewiring_check(p, m, k, h):
    """Direct physical rewiring versus the orbit formula on fixed hole sets."""
    r = (m,)*p
    n = m*p
    group = tuple(permutations(range(n)))
    mats = {x: sr.action((), r, x) for x in group}
    short = tuple(permutations(range(h)))
    # Jucys product evaluated independently as the p^cycles convolution.
    kernel = np.zeros((len(short),len(short)))
    for j, a in enumerate(short):
        for i, b in enumerate(short):
            perm = tuple(a.index(x) for x in b)
            seen = set()
            cycles = 0
            for u in range(h):
                if u not in seen:
                    cycles += 1
                    while u not in seen:
                        seen.add(u)
                        u = perm[u]
            kernel[i, j] = p**cycles
    # Evaluate on a small selection of ordinary labels, all internal permutations.
    pairs = [(group[0], group[-1]), (group[-1],group[-1]),
             (group[len(group)//3], group[len(group)//2])]
    raw, expected = [], []
    for left, right in pairs:
        a, b = mats[left], mats[right]
        unit = np.sqrt(density(r))
        values = []
        for z in short:
            extra = tuple(range(n-h))+tuple(n-1-z.index(i) for i in reversed(range(h)))
            values.append(unit*a @ mats[extra] @ b.T)
        raw.append(np.linalg.solve(kernel, np.array(values).reshape(len(short),-1)))
        out = np.zeros((len(short), len(a), len(a)))
        for mu in sr.shapes(h):
            if mu and mu[0]>m:
                continue
            nu = complement(p, m, mu)
            idx = {w:i for i, w in enumerate(sr.words((), r))}
            cols = np.array([[idx[x+tuple(p+1-i for i in reversed(u))]
                              for x in sr.words((), nu)] for u in sr.words((), mu)])
            g = prod((m-j+i)/(p+j-i) for i,x in enumerate(mu) for j in range(x))
            amp = density(r)*sqrt(density(mu)*g/density(nu))
            for j, z in enumerate(short):
                mat = sr.action((), mu, z)
                for u, xu in enumerate(cols):
                    for v, xv in enumerate(cols):
                        out[j] += amp*mat[v,u]*(a[:, xu] @ b[:, xv].T)
        expected.append(out.reshape(len(short), -1))
    return np.array(raw), np.array(expected)
