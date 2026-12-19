"""Sparse terminal Clifford frame for the shifted square shape.

The exact residues witness positive definiteness. Floating sparse rows
are a numerical reference for docs/qft/spin/square-frame.md.
"""

from fractions import Fraction
from math import fsum, prod, sqrt

import numpy as np

if __package__:
    from .spin_phase import corner_pairs
else:
    from spin_phase import corner_pairs


def even_node(i):
    return i*(2*i+1)


def odd_node(i):
    return (i+1)*(2*i+1)


def weight(i, j):
    """Positive off-diagonal magnitude, including the edge at zero."""
    if i == j:
        raise ValueError("an edge needs distinct corners")
    x, y = even_node(i), even_node(j)
    return Fraction(x+y, (x-y)**2-x-y)


def gram(p):
    return np.array([[1. if i == j else -float(weight(i, j))
                      for j in range(p)] for i in range(p)])


def residues(last):
    """Interlacing partial fractions at indices 0 through last, inclusive."""
    a = [even_node(i) for i in range(last+1)]
    d = [odd_node(i) for i in range(last)]
    return tuple(Fraction(prod(x-y for y in d), prod(x-y for y in a if y != x))
                 for x in a)


def scaling(p):
    """Ratios of residues in the limit of infinitely many corners."""
    if type(p) is not int or p < 1:
        raise ValueError("expected a positive side")
    h = [Fraction(1)]
    for i in range(p-1):
        h.append(h[-1]*(1+Fraction(1, 4*(i+1)**2*(4*i+1))))
    return tuple(h)


def _pieces(p, start, end, width, degree):
    """Nonnegative rank-one pieces of each separated off-diagonal box."""
    left = range(start, start+width)
    right = range(end, min(p, end+width))
    c = odd_node(start-1)
    scale = even_node(end)-c
    # H_t(x,y) = x*H_{t-1}(x,y) + y**t, initially H_0 = 1.
    powers = [1.]*width
    h = [1.]*width
    for t in range(degree+1):
        r = [(j, (scale/(even_node(j)-c))**t/(even_node(j)-c)**2)
             for j in right]
        yield list(zip(left, h, strict=True)), [(j, z*even_node(j)) for j, z in r]
        yield [(i, z*even_node(i)) for i, z in zip(left, h, strict=True)], r
        for k, i in enumerate(left):
            powers[k] *= (odd_node(i-1)-c)/scale
            h[k] = (odd_node(i)-c)/scale*h[k]+powers[k]


def sparse_frame(p, degree):
    """Rows of the degree-truncated Gram factor and number of modes."""
    if type(degree) is not int or degree < 0:
        raise ValueError("expected a nonnegative degree")
    h = list(map(float, scaling(p)))
    rows = [{} for _ in range(p)]
    size = 0

    def put(values):
        nonlocal size
        for i, z in values:
            rows[i][size] = z/h[i]
        size += 1

    def haar(mass, scale):
        if len(mass) < 2:
            return
        split = len(mass)//2
        x, y = mass[:split], mass[split:]
        a, b = (fsum(v for _, v in part) for part in (x, y))
        # Evaluate without dividing by products of two small probabilities.
        put([(i, scale*(v/a)*sqrt(a*b/(a+b))) for i, v in x]
            + [(j, -scale*(v/b)*sqrt(a*b/(a+b))) for j, v in y])
        haar(x, scale)
        haar(y, scale)

    def edge_group(left, right):
        x = [(i, h[i]*u) for i, u in left if u > 0]
        y = [(i, h[i]*u) for i, u in right if u > 0]
        a, b = (fsum(v for _, v in part) for part in (x, y))
        if not a or not b:
            return
        scale = sqrt(a*b)
        x = [(i, u/a) for i, u in x]
        y = [(i, u/b) for i, u in y]
        put([(i, scale*v) for i, v in x]+[(j, -scale*v) for j, v in y])
        haar(x, scale)
        haar(y, scale)

    for i in range(p-1):
        edge_group([(i, 1.)], [(i+1, float(weight(i, i+1)))])
    for start, end, width in corner_pairs(p):
        for x, y in _pieces(p, start, end, width, degree):
            edge_group(x, y)
    for i, row in enumerate(rows):
        row[size] = sqrt(1-fsum(z*z for z in row.values()))
        size += 1
    return rows, size
