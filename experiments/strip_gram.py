"""Exact backward probabilities for (rectangle + top row) times rectangle.

Rows returned by the probability routines are zero-based. The dense Young
calculations are independent checks for small sizes only.
"""
from fractions import Fraction
from math import prod

import numpy as np


def marked(p, r, k):
    return (r+k,) + (r,)*(p-1)


def _padded(shape, n):
    if len(shape) > n:
        raise ValueError("shape exceeds row cap")
    return tuple(shape) + (0,)*(n-len(shape))


def remove(shape, i):
    out = list(shape)
    out[i] -= 1
    return tuple(x for x in out if x)


def intervals(p, r, t):
    """Return (gamma, lambda) or None for a forbidden product."""
    if len(t) > 2*p:
        return None
    t = _padded(t, 2*p)
    upper = tuple(x-r for x in t[:p])
    lower = tuple(r-x for x in reversed(t[p:]))
    if lower[-1] < 0 or any(a < b for a,b in zip(upper,lower)):
        return None
    if any(a < b for a,b in zip(lower,upper[1:])):
        return None
    return upper, lower


def branches(p, r, t):
    """Specht probability by last row at any positive strip size."""
    gamma, lam = intervals(p,r,t)
    k = sum(gamma)-sum(lam)
    if k < 1:
        raise ValueError("positive strip size required")
    roots = {}
    for i, (g,l) in enumerate(zip(gamma,lam,strict=True)):
        if g > l:
            shift = p-i-Fraction(1,2)
            roots[i] = g+shift
            roots[2*p-1-i] = -l-shift
    answer = {}
    for i,z in roots.items():
        h = (z-Fraction(1,2))*(z+p+r-Fraction(1,2))/(k*(p+r+k-1))
        h *= prod((z+x)/(z-x) for j,x in roots.items() if j != i)
        if h:
            answer[i] = h
    return answer


def pieri_last(start, end):
    """Conditional last-step probabilities in a symmetric up-path."""
    start = _padded(start,len(end))
    k = sum(end)-sum(start)
    active = [i for i,(a,b) in enumerate(zip(start,end,strict=True)) if a != b]
    return {i: Fraction(end[i]-start[i], k) * prod(
        Fraction(end[i]-i-start[j]+j, end[i]-i-end[j]+j)
        for j in active if j != i) for i in active}


def fixed_gram(p,r,k,l):
    """Top-only path, with k and l marks on the two margins."""
    def ratio(n,h):
        return prod(Fraction(n+i,n+r+i) for i in range(h))
    return ratio(p,k)*ratio(p,l)/ratio(2*p,k+l)


def young_branches(p,r,t):
    """Recouple the extra singleton directly with skew Young permutations."""
    if __package__:
        from . import square_recoupling as sr
    else:
        import square_recoupling as sr
    k = sum(t)-2*p*r
    old = marked(p,r,k-1)
    new = marked(p,r,k)
    rect = (r,)*p
    index = {w:i for i,w in enumerate(sr.words(old,t))}
    inp = np.zeros(len(index))
    col, = sr.subduction(new,rect,t)
    for w,c in zip(sr.words(new,t),col[:,0],strict=True):
        inp[index[(1,)+w]] = c
    out = sr.action(old,t,(p*r,)+tuple(range(p*r))) @ inp
    result = {}
    for w,i in index.items():
        result[w[-1]-1] = result.get(w[-1]-1,0.) + out[i]**2
    return {i:x for i,x in result.items() if x > 1e-16}


def young_fixed(p,r,k,l):
    """Project the two independently marked rectangle factors onto a fixed path."""
    if __package__:
        from . import square_recoupling as sr
    else:
        import square_recoupling as sr
    a = (r,)*p
    nu = (r,)*(2*p)
    t = marked(2*p,r,k+l)
    left = marked(p,r,k)
    right = marked(p,r,l)
    index = {w:i for i,w in enumerate(sr.words(a,t))}
    chosen = np.zeros(len(index))
    inp = np.zeros(len(index))
    flat, = sr.subduction(a,a,nu)
    for w,c in zip(sr.words(a,nu),flat[:,0],strict=True):
        chosen[index[w+(1,)*(k+l)]] = c
    col, = sr.subduction(left,right,t)
    j = sr.words((),right).index(sr.words((),a)[0]+(1,)*l)
    for w,c in zip(sr.words(left,t),col[:,j],strict=True):
        inp[index[(1,)*k+w]] = c
    n = p*r
    perm = tuple(range(n,n+k))+tuple(range(n))+tuple(range(n+k,n+k+l))
    return (chosen @ sr.action(a,t,perm) @ inp)**2
