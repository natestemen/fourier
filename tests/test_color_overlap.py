"""Small exact group-algebra checks for the first-count tail bound."""

from collections import Counter
from itertools import combinations, permutations, product

import pytest


def swap(g, i, j):
    h = list(g)
    h[i], h[j] = h[j], h[i]
    return tuple(h)


def cells(g, n):
    """g sends a V name to its H partner."""
    return tuple(2*(i >= n)+(j >= n) for i, j in enumerate(g))


def moves(g, n, up):
    src = cells(g, n)
    for i, j in combinations(range(len(g)), 2):
        if {src[i], src[j]} == ({1, 2} if up else {0, 3}):
            yield swap(g, i, j)


@pytest.mark.parametrize("size,n", [(5, 2), (6, 4), (7, 4)])
def test_commutator_columns(size, n):
    for g in permutations(range(size)):
        lhs = Counter()
        for up, sign in ((True, 1), (False, -1)):
            for u in moves(g, n, up):
                for h in moves(u, n, not up):
                    lhs[h] += sign
        # Select both neighbors from the original matching. The two
        # shared-edge choices are independent within their portions.
        s = cells(g, n)
        rhs = Counter({g: s.count(1)*s.count(2)-s.count(0)*s.count(3)})
        for i, cell in enumerate(s):
            for a, b in product(range(size), repeat=2):
                if s[a] == cell ^ 2 and s[b] == cell ^ 1:
                    h = swap(swap(g, i, a), i, b)
                    rhs[h] += 1 if cell in (0, 3) else -1
        assert lhs == rhs


def test_shared_center_square():
    for size in range(2, 10):
        for n in range(1, size):
            a, c = range(n), range(n, size)
            g = tuple(range(size))
            lhs = Counter(swap(swap(g, i, b), i, d) for i, b, d in product(a, c, c))
            rhs = Counter({g: len(a)*len(c)})
            # Here arrays record the image of each point. Right multiply
            # first by the within-C transposition and then by the cross one.
            for i, b, d in product(a, c, c):
                if b != d:
                    rhs[swap(swap(g, b, d), i, b)] += 1
            assert lhs == rhs


def content(shape):
    return sum(x*(x+1-2*i)//2 for i, x in enumerate(shape, 1))


def complement(shape, w, h):
    return tuple(w-x for x in reversed(shape+(0,)*(h-len(shape))) if x < w)


@pytest.mark.parametrize("k,t", [(4, 2), (8, 3), (4, 4)])
def test_diagonal_rectangles(k, t):
    q = k*t
    alpha, beta = (q,)*t, (2*t,)*(q//2)
    for nu in product(range(t, 2*t+1), repeat=t):
        if tuple(sorted(nu, reverse=True)) != nu:
            continue
        d = sum(nu)-t*t
        xi, eta = complement(nu, q, t), complement(nu, 2*t, q//2)
        raw = content(alpha)+content(beta)-content(xi)-content(eta)-content(nu)
        assert raw == (q//2+t)*sum(nu)-3*content(nu)
        assert content(nu) <= 2*t*d
        if 10*d <= t*t:
            assert 5*(raw-q*d) >= 2*q*t*t
