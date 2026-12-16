"""Small exact checks for coherent uniform rectangular tableaux.

These routines enumerate outcomes. They are independent of the proposed
bounded-arity cost of sampling and conditional erasure.
"""
from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations
from math import comb, prod


def corners(shape):
    return tuple(i for i,x in enumerate(shape)
                 if i+1 == len(shape) or x > shape[i+1])


def remove(shape, i):
    a = list(shape)
    a[i] -= 1
    return tuple(x for x in a if x)


@lru_cache(maxsize=None)
def dim(shape):
    if not shape:
        return 1
    return sum(dim(remove(shape,i)) for i in corners(shape))


def down(shape):
    return {shape[i]-i-1:F(dim(remove(shape,i)),dim(shape)) for i in corners(shape)}


def particles(shape,p):
    return tuple(x+p-i-1 for i,x in enumerate(shape+(0,)*(p-len(shape))))


def rational(z,shape,p):
    return z*prod((z-x-1)/(z-x) for x in particles(shape,p))


def column(shape,j):
    return sum(a>j for a in shape)


def moves(shape,cell):
    i,j = cell
    return (tuple((i,y) for y in range(j+1,shape[i]))
            +tuple((x,j) for x in range(i+1,column(shape,j))))


def walk_paths(shape):
    """Unconditional probabilities from the direct uniform hook walk."""
    def walk(path,weight):
        steps = moves(shape,path[-1])
        if not steps:
            yield path,weight
        for x in steps:
            yield from walk(path+(x,),weight/len(steps))
    for i,x in enumerate(shape):
        for j in range(x):
            yield from walk(((i,j),),F(1,sum(shape)))


def _visits(gaps):
    """The last index, at gap zero, is visited with certainty."""
    n = len(gaps)-1
    for h in range(n+1):
        for v in combinations(range(n),h):
            yield v+(n,),prod(F(1 if i in v else x,1+x) for i,x in enumerate(gaps[:-1]))


def reverse_paths(shape,u):
    """Conditional proposal made from independent rows and columns."""
    v = shape[u]-1
    a = [shape[i]-1-v+u-i for i in range(u+1)]
    b = [column(shape,j)-1-u+v-j for j in range(v+1)]
    assert a[-1] == b[-1] == 0
    def merge(rows,cols,pre,w):
        i,j = rows[0],cols[0]
        now = pre+((i,j),)
        if i == u and j == v:
            yield now,w
        if i != u:
            yield from merge(rows[1:],cols,now,w*F(a[i],a[i]+b[j]))
        if j != v:
            yield from merge(rows,cols[1:],now,w*F(b[j],a[i]+b[j]))
    for rows,wr in _visits(a):
        for cols,wc in _visits(b):
            yield from merge(rows,cols,(),wr*wc)


def capacities(h):
    small = 1 << (h-1).bit_length()
    large = F(2*h,small)-1
    return {small:1-large,2*small:large}


def weights(p,r,q):
    """Distribution in a rectangle at an independent binomial time."""
    n = p*r
    rect = (r,)*p
    for z in combinations(range(p+r),p):
        parts = tuple(x-p+i+1 for i,x in enumerate(z[::-1]))
        shape = tuple(x for x in parts if x)
        comp = tuple(r-x for x in parts[::-1] if x<r)
        t = sum(shape)
        bridge = F(dim(shape)*dim(comp), dim(rect))
        yield shape,bridge*comb(n,t)*q**t*(1-q)**(n-t)


def dpp_weight(shape,p,r,q):
    """Unnormalized orthogonal polynomial ensemble on the particles."""
    z = particles(shape,p)
    h = p+r-1
    return (prod((x-y)**2 for x,y in combinations(z,2))
            *prod(comb(h,x)*q**x*(1-q)**(h-x) for x in z))


def second_moments(p,r,q):
    law = dict(weights(p,r,q))
    lhs,rhs = defaultdict(F),defaultdict(F)
    for shape,w in law.items():
        z = set(particles(shape,p))
        for c,rate in down(shape).items():
            lhs[p+c] += w*(sum(shape)*rate)**2
        for x in range(1,p+r):
            if x-1 in z and x not in z:
                rhs[x] += w*F(q,1-q)*x*(p+r-x)
    return lhs,rhs


def add_residues(shape,i):
    child = remove(shape,i)
    c = shape[i]-1-i
    old,new = down(child), down(shape)
    m = sum(child)
    estimate = {x:v*F(m,m+1)*(1-F(1,(x-c)**2)) for x,v in old.items()}
    estimate[c] = 1-sum(estimate.values())
    return {x:v for x,v in estimate.items() if v},new


def guess(start,proposed):
    """Clamped and resorted prefix guess for the parallel iteration."""
    return tuple(sorted((x for i,h in enumerate(start)
                         if (x:=max(0,h-proposed.count(i)))>0),reverse=True))


def l1(a,b):
    n = max(len(a),len(b))
    return sum(abs(x-y) for x,y in zip(a+(0,)*(n-len(a)), b+(0,)*(n-len(b)),strict=True))
