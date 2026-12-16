"""Controlled Helmert sweeps and the one-mark incoming polar circuit checks."""
from itertools import combinations
from math import comb, exp, lgamma, log, sqrt

import numpy as np


def helmert_sweep(n, m):
    """Full orthogonal extension. Columns m and m+1 are empty on the promise."""
    if not 0 <= m <= n:
        raise ValueError("mark outside register")
    u = np.eye(n+1)
    for carry, sites in ((m,range(m)),(m+1,range(n,m+1,-1))):
        for x in sites:
            d = abs(carry-x)
            c,s = sqrt(d/(d+1)),1/sqrt(d+1)
            u[[x,carry]] = np.array([[c,s],[-s,c]]) @ u[[x,carry]]
    return u


def _score(n, sites, marked):
    return sum(log(comb(n,x)) for x in sites)-log(marked+1)/2


def projected(n, p):
    """Projected isometry after erasing the mark and multiplying the overlap."""
    sub = tuple(y[::-1] for y in combinations(range(n+1),p-1))
    rows = tuple((a,y) for a in range(n+1) for y in sub)
    src = tuple((x[::-1],i) for x in combinations(range(n+1),p)
                for i in range(p) if x[p-1-i]+1 not in x)
    b = np.zeros((len(rows),len(src)))
    u = [helmert_sweep(n,m) for m in range(n+1)]
    for j,(x,i) in enumerate(src):
        m = x[i]
        occ = x[:i]+x[i+1:]
        score = _score(n,x,m)
        for k,y in enumerate(sub):
            a = sum(x)-sum(y)
            if not 0<=a<=n:
                continue
            amp = np.linalg.det(u[m][np.ix_(y,occ)])
            loss = abs(_score(n,y+(a,),a)-score)
            b[a*len(sub)+k,j] = (-1)**i*amp*exp(-loss)/sqrt(n+1)
    return rows,src,b


def endpoint_expectation(n,x):
    """Expected upper envelope of the marked coefficient with scalar monomial x."""
    def moment(shape,power):
        return exp(lgamma(shape+power/2)-lgamma(shape))
    h = n-x
    if 2*x>=n:
        return (1/(x+1) + moment(h+1,1)*moment(h+1,-1)
                *moment(x+2,-1)*moment(x+1,-1))
    return 1/h + moment(x+1,1)*moment(x+2,-1)*moment(h+1,-1)**2


def geometric_overlap(grid,length,delta):
    """Two normalized non-cyclic geometric tails, shifted by delta grid steps."""
    d = abs(delta)
    if d>=length:
        return 0.
    return exp(-grid*d)*(-np.expm1(-2*grid*(length-d)))/(-np.expm1(-2*grid*length))


def variance_bound(n):
    return 1+16*(n+1)*(1+log(2*(n+1)))
