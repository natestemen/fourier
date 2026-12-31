"""Tiny induced-carrier matrices and a single-column buffer check."""
from itertools import combinations
from math import prod, sqrt
from collections import Counter

import numpy as np

from .frame_algebraic import rooks, masks, falling
from .merge_pulse_bound import _induce, row
from . import square_recoupling as sr


def labels(k, r):
    return [x for x in rooks(k) if len(x) == r]


def carrier(k, lam, a, b):
    result = []
    for x in labels(k, sum(lam)):
        u, v = masks(x)
        i, j = [tuple(z for z in range(k) if z not in occupied) for occupied in (u, v)]
        g = dict((s, t) for t, s in x)
        pi = tuple(u.index(g[z]) for z in v)
        result.append((_induce(lam, a, i) @ sr.action((), lam, pi)
                       @ _induce(lam, b, j).T).ravel())
    return sqrt(sr.density(lam))*np.stack(result)


def deletion(k, l):
    return np.array([[set(y) <= set(x) for x in labels(k, k-1)]
                     for y in labels(k, k-1-l)], float)/sqrt(falling(k-1, l))


def difference(a, b):
    return [j-i for i, r in enumerate(a)
            for j in range(b[i] if i < len(b) else 0, r)]


def pi(a, lam, nu):
    x, = difference(a, lam)
    return prod(1+1/(x-y) for y in difference(lam, nu))/(sum(a)-sum(nu))


def margin_pairs(k, lam):
    candidates = [a for a in sr.shapes(k) if sr.subduction(lam, row(k-sum(lam)), a)]
    return [(a,b) for a in candidates for b in candidates]


def centered_column(n, l, b, sides, common=False):
    """Use initial diagonal edges, hole n. Sum labeled deletion and swap choices."""
    out = Counter()
    count = 0
    for deleted in combinations(range(n), l):
        kept = set(range(n)).difference(deleted)
        for buf in combinations(sorted(kept), b):
            active = deleted+buf
            for left in (buf if common else active):
                for right in ((left,) if common else active):
                    count += 1
                    for x in range(1+int(0 in sides)):
                        for y in range(1+int(1 in sides)):
                            dest = tuple(sorted((n if x and t == left else t,
                                                 n if y and t == right else t) for t in kept))
                            out[dest] += (-1)**(x+y)
    return {key: v/count for key, v in out.items()}
