"""Finite references for deletion characteristics and arbitrary endpoints.

The state spaces are exhaustively enumerated. These checks concern the
identities used in the proof, not a simulation of the proposed circuit.
"""
from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from math import comb, factorial, isqrt, prod

if __package__:
    from .square_sampler import corners, dim, remove
    from .streaming_induction import add_row, tableaux
else:
    from square_sampler import corners, dim, remove
    from streaming_induction import add_row, tableaux


def rates(shape):
    m = sum(shape)
    law = {}
    for i in corners(shape):
        child = remove(shape,i)
        law[shape[i]-1-i] = child,F(m*dim(child),dim(shape))
    return law


def rational(shape,z,pad=0):
    """Unshifted determinant expression, rational for rational z."""
    rows = shape+(0,)*pad
    return (z+len(rows))*prod((z-a-1)/(z-a)
                             for i,w in enumerate(rows) for a in (w-i-1,))


def generator(shape,z):
    old = rational(shape,z)
    return sum(rate*(rational(child,z)-old)
               for child,rate in rates(shape).values())


@lru_cache(maxsize=None)
def continuations(outer,inner):
    """Count paths by deleting a box of the outer shape."""
    if len(inner)>len(outer) or any(a>b for a,b in zip(inner,outer)):
        return 0
    if outer==inner:
        return 1
    return sum(continuations(remove(outer,i),inner) for i in corners(outer))


def fixed_laws(outer):
    """All fixed-size laws by the branching chain from the endpoint."""
    law = {outer:F(1)}
    for m in range(sum(outer),-1,-1):
        yield m,law
        nxt = defaultdict(F)
        for shape,p in law.items():
            for child,rate in rates(shape).values():
                nxt[child] += p*rate/m
        law = nxt


def binomial_flow(outer,u):
    """Compare the exact time derivative to incoming minus outgoing rates."""
    n = sum(outer)
    dt,flow = {},defaultdict(F)
    for m,law in fixed_laws(outer):
        weight = comb(n,m)*u**m*(1-u)**(n-m)
        for shape,p in law.items():
            mass = p*weight
            dt[shape] = mass*((n-m)*u/(1-u)-m)
            flow[shape] -= m*mass
            for child,rate in rates(shape).values():
                flow[child] += rate*mass
    return dt,flow


def falling(z,k):
    return prod(range(z-k+1,z+1))


def row_divided_difference(shape,k,pad=0):
    """Leading Lagrange coefficient divided by the size falling factorial."""
    h = len(shape)+pad
    sites = tuple(w+h-i-1 for i,w in enumerate(shape+(0,)*pad))
    coeff = sum(F(falling(x,h+k-1),prod(x-y for y in sites if x!=y))
                for x in sites)
    return coeff/F(falling(sum(shape),k))


def all_cuts(p,r,m):
    """Construct all rectangle words using straight prefixes and reversed suffixes."""
    for shape,prob in dict(fixed_laws((r,)*p))[m].items():
        comp = tuple(r-w for w in reversed(shape+(0,)*(p-len(shape))) if w<r)
        words = {left+tuple(p+1-i for i in right[::-1])
                 for left in tableaux(shape) for right in tableaux(comp)}
        yield shape,prob,words


def prefix(word,m):
    shape = ()
    for row in word[:m]:
        shape = add_row(shape,row)
    return shape


def batch_sizes(n,p,r,scale):
    """Use a small artificial scale in place of the polylog safety factor."""
    m = n
    while m:
        size = max(1,min(p,isqrt(n*m)//r,isqrt(n-m+1))//scale)
        yield m,size
        m -= size
