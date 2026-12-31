"""Charge reduction of the two-list scattering gate with a signed child.

Dense reference only. The sweep uses no tensor-product ordering conventions
from the independent solution of the resonant ODE.
"""
from functools import lru_cache
from itertools import permutations
from math import factorial, sqrt

import numpy as np
from scipy.special import loggamma

from .frame_tree import collision, grid, levels
from .frame_geometric import pair_phase
from .pieri_stream import bases, direct, difference, stream_column
from .streaming_induction import tableau_contents, tableaux
from .strip_lift import representation


def split_vectors(shape, k, sign, right):
    """Columns in the physical word basis at a fixed second A index."""
    n = sum(shape)
    inputs, _ = bases(shape, k, sign)
    ids = {entry: i for i, entry in enumerate(inputs)}
    paths = tableaux(shape)
    f = np.zeros((factorial(n+k), len(inputs)))
    for i, word in enumerate(permutations(range(1, n+k+1))):
        suffix = word[n:]
        subset = tuple(sorted(suffix))
        ranks = tuple(sorted(word[:n]).index(x)+1 for x in word[:n])
        parity = sum(x > y for j, x in enumerate(suffix) for y in suffix[j+1:])
        coeff = representation(shape, ranks)[:, right]
        for p, c in zip(paths, coeff, strict=True):
            f[i, ids[subset, p]] = sign**parity * c
    return sqrt(len(paths)/(factorial(n)*factorial(k))) * f


@lru_cache(maxsize=None)
def scatter(n, k, g):
    """The unsimplified one-node operation of frame-tree (3)."""
    words = np.array(tuple(permutations(range(n+k))))
    swaps = grid(n+k)[1]
    result = np.eye(len(words))
    for p, x in levels(words, swaps, 0, n, n+k):
        result = collision(p, x, g) @ result
    return result


@lru_cache(maxsize=None)
def strip_phase(inner, outer, sign, g):
    """Endpoint correction to the two edge phases."""
    def h(z):
        return loggamma(1+1j*g*z).imag

    old = tableau_contents(tableaux(inner)[0])
    cells = difference(inner, outer)
    angle = .5*sum(h(d) + sum(h(d-p+1)+h(d-p-1)-2*h(d-p) for p in old)
                   for d in cells)
    angle -= .5*sign*sum(h(x-y+1)-h(x-y-1) for i,x in enumerate(cells)
                        for y in cells[:i])
    return np.exp(1j*angle)


def compressed(shape, k, sign, g):
    """Ordinary inverse Pieri after a diagonally phased Hecke Pieri."""
    inputs, outputs = bases(shape, k, sign)
    q = np.zeros((len(outputs), len(inputs)), complex)
    out = {entry: i for i, entry in enumerate(outputs)}
    for j, (subset, p) in enumerate(inputs):
        col = stream_column(p, subset, sign, -np.pi*g)
        for (mu, t), c in col.items():
            q[out[mu,t],j] = c*pair_phase(t,g)*strip_phase(shape,mu,sign,g)/pair_phase(p,g)
    return direct(shape,k,sign).T @ q


def increasing_strip(p, subset):
    """Greedy insertion of a sorted row by rows, labels numbered from one."""
    m = len(p)+len(subset)
    old_labels = [x for x in range(1,m+1) if x not in subset]
    result = [None]*m
    carry = list(subset)
    for r in range(1, max(p,default=0)+2):
        old = [x for x,u in zip(old_labels,p,strict=True) if u == r]
        count = 0
        bumps = []
        for z in sorted(carry+old):
            if z in carry:
                count += 1
            elif count:
                count -= 1
                bumps.append(z)
                continue
            result[z-1] = r
        carry = bumps
    return tuple(result)


def reverse_strip(shape, t):
    """Invert the row insertion using a scan in descending order."""
    result = {}
    bumps = []
    for r in range(max(t,default=0),0,-1):
        row = [z for z,u in enumerate(t,1) if u == r]
        old_count = shape[r-1] if r <= len(shape) else 0
        free = len(row)-old_count
        carry = row[len(row)-free:]
        count = 0
        for z in sorted(row[:len(row)-free]+bumps,reverse=True):
            if z in bumps:
                count += 1
            elif count:
                count -= 1
                carry.append(z)
                continue
            result[z] = r
        bumps = sorted(carry)
    return tuple(bumps), tuple(result[z] for z in sorted(result))


def vacancies(initial, requests):
    """All successor replacements by one strictly increasing subsequence pass."""
    from .reversible_rsk import row
    points = [(i, (v,-i)) for i,v in enumerate(tuple(initial)+tuple(requests))]
    _, _, bumps = row(points)
    assert len(bumps) == len(requests)
    return tuple(val for i,(val,_) in bumps)


def decreasing_strip(p, subset):
    """A star consumes the first positive vacancy via its own sentinel."""
    m = len(p)+len(subset)
    old = iter(p)
    requests = tuple(t-m-1 if t in subset else next(old) for t in range(1,m+1))
    return vacancies(range(1,m+1), requests)


def reverse_decreasing(shape, t):
    """The reversed successor pass needs only the ordered sentinel population."""
    m = len(t)
    free = tuple(r for r in range(1,m+1) if t.count(r)==(shape[r-1] if r<=len(shape) else 0))
    sentinels = tuple(range(-m, -sum(shape)))
    current = sentinels+free
    reverse = vacancies(tuple(-v for v in reversed(current)), tuple(-i for i in reversed(t)))
    req = tuple(-v for v in reversed(reverse))
    return tuple(i for i,r in enumerate(req,1) if r<0),tuple(r for r in req if r>0)
