"""Exact finite-difference polynomials for two horizontal external carriers.

The determinant and its residue compression use no Young generators or grid
history sums. Tiny examples can be checked against either reference.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, zip_longest
from math import factorial, prod, sqrt

import numpy as np

if __package__:
    from .pieri_stream import difference
    from .signed_tile import tile_bases
else:
    from pieri_stream import difference
    from signed_tile import tile_bases


def row(n):
    return (n,) if n else ()


def bounds(r, s):
    a = tuple(min(i,j) for i,j in zip(r, s))
    b = tuple(max(i,j) for i,j in zip_longest(r, s, fillvalue=0))
    return a, b


@lru_cache(maxsize=1024)
def density(shape):
    n = len(shape)
    z = [x+n-i for i, x in enumerate(shape, 1)]
    return F(prod(x-y for x,y in combinations(z, 2)), prod(factorial(x) for x in z))


def coupling(a, b):
    return prod((F(y-x+1, y-x) for x in a for y in b), start=F(1))


def evaluate(y, q):
    # Cancel common content factors BEFORE evaluation. The two strips can
    # include the same content on distinct diagonally aligned boxes.
    points = set(q)
    return F(prod(x+1-y for x in q if x+1 not in points),
             prod(x-y for x in q if x-1 not in points))


def _det(matrix):
    """Small exact Gaussian elimination, no floating point Vandermonde solve."""
    a = [list(map(F, row)) for row in matrix]
    f = F(1)
    for i in range(len(a)):
        k = next((k for k in range(i,len(a)) if a[k][i]), None)
        if k is None:
            return F(0)
        if k != i:
            a[i],a[k] = a[k],a[i]
            f = -f
        f *= a[i][i]
        for j in range(i+1,len(a)):
            t = a[j][i]/a[i][i]
            a[j] = [x-t*y for x,y in zip(a[j],a[i])]
    return f


def difference_poly(m, q):
    """The degree-|m| polynomial on the output contents q."""
    h = len(m)
    w = [evaluate(x, q) for x in m]
    return _det([[u*(x+1)**j-x**j for j in range(h)] for x,u in zip(m,w)]) / prod(
        y-x for x,y in combinations(m,2))


def subset_poly(m, q, *, absolute=False):
    """Expand by shifted rows. Non-suffix choices have zero weight."""
    total = F(0)
    for l in range(len(m)+1):
        for t in combinations(m, l):
            c = coupling([x for x in m if x not in t], t)
            total += (1 if absolute else (-1)**(len(m)-l))*c*prod(evaluate(y,q) for y in t)
    return total


def residue_poly(m, b, t):
    """A determinant of order (# active addition rows) minus one."""
    h = sum(t)-sum(b)
    if not m:
        return F(1)
    blocks = [tuple(range(x-i+1,y-i+2))
              for i,(x,y) in enumerate(zip_longest(b,t,fillvalue=0),1) if y>x]
    n = len(blocks)-1
    points = sum(blocks,())
    assert len(set(points)) == len(points)
    residues = {z: F(1,prod(z-w for w in points if w != z)) for z in points}

    def moment_det(roots):
        return _det([[sum(residues[z]*prod(z-y for y in roots)*z**j for z in sites)
                      for j in range(n)] for sites in blocks[:-1]])
    pivot = prod(j-h for j in range(len(m)))
    denom = prod(y-block[0] for y in m for block in blocks)
    return (-1)**(len(m)*n)*pivot*moment_det(m)/moment_det(())/denom


def exact_data(r, s, kappa, t):
    """Return positive squared factors, polynomial and the two content lists."""
    a,b = bounds(r,s)
    m, q = difference(kappa, a), difference(b,t)
    fixed = difference(a,b)
    h = len(q)
    w = factorial(h)*density(t)/density(b)*coupling(fixed,q)
    d2 = density(kappa)/density(a)*F(factorial(h-len(m)),factorial(h))*coupling(m,fixed)
    return w,d2,difference_poly(m,q),m,q


def matrix(r, s, h):
    ins, outs = tile_bases(r,s,h,1)
    u = np.empty((len(outs),len(ins)))
    for i,t in enumerate(outs):
        for j,(k,_) in enumerate(ins):
            w,d2,p,_,_ = exact_data(r,s,k,t)
            u[i,j] = sqrt(w*d2)*float(p)
    return ins,outs,u


if __name__ == "__main__":
    for r, s, h in [((4,2),(4,2),3), ((4,2),(3,2,1),3), ((5,3,1),(5,3,1),4)]:
        ins,outs,u = matrix(r,s,h)
        print(r,s,h,len(ins),np.max(abs(u.T@u-np.eye(len(ins)))))
