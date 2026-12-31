"""A third marked margin. Compare the subsequence rule with independent RSK."""

from bisect import bisect_right
from collections import Counter
from itertools import product

import numpy as np

from .box_channels import _dual, _inside, _pad, _trim
from .hecke_barrier import shapes
from .merge_crystal import inverse_rsk, lr_rows, partition, row_reading
from .merge_diagrams import copies


def shifted_copies(p, inner, outer, marks):
    """The inner dominant weight can have last part -1."""
    shift = max(0, -inner[-1])
    return copies(p, tuple(x+shift for x in inner), tuple(x+shift for x in outer), marks)


def increments(a, d, i, companion):
    """One reverse LIS pass, then a suffix maximum. Row numbers are one-based."""
    longest = [0]*(i+1)
    tails = []
    for row in companion:
        for z in reversed(row):
            if z > i:
                continue
            slot = bisect_right(tails, -z)
            if slot == len(tails):
                tails.append(-z)
            else:
                tails[slot] = -z
            longest[z] = max(longest[z], slot+1)
    for s in reversed(range(1, i)):
        longest[s] = max(longest[s], longest[s+1])
    previous = 0
    result = []
    for s in range(1,i+1):
        current = max(previous, longest[s]-a[s-1]+d[i-1])
        result.append(current-previous)
        previous = current
    return tuple(result)+(0,)*(len(a)-i)


def direct_grid(p, r, a, d, top, left):
    """Compute the full patch from the two prescribed boundary chains."""
    grid = np.zeros((p+1, p+1, 2*p), dtype=int)
    for edge, tableau in ((grid[0], top), (grid[:, 0], left)):
        for v in range(p+1):
            edge[v, :v] = [r+sum(z <= v for z in row) for row in tableau[:v]]
            edge[v, v:p] = a[v:]
    ext = d+(0,)*p
    for u,v in product(range(1,p+1), repeat=2):
        n,w = grid[u-1,v],grid[u,v-1]
        grid[u,v] = np.maximum(n,w)
        grid[u,v,0] += ext[u+v-2]-ext[u+v-1]
        grid[u,v,1:] += np.minimum(n,w)[:-1]-grid[u-1,v-1,:-1]
    return grid


def strip_arrows(p, r, theta, eta):
    """Incoming copies for which b/c is supported on a single row."""
    f = sum(theta)-sum(eta)
    assert f>0
    for d in _inside(p, r):
        c = _trim(_dual(d,r))
        for a in _inside(p, r+sum(eta)):
            if sum(a) != sum(d)+sum(eta) or any(x<y for x,y in zip(a,d)):
                continue
            left = copies(p,d,a,eta)
            if not left:
                continue
            for i in range(1,p+1):
                if i<p and d[i-1]-d[i]<f:
                    continue
                base = tuple(x-f*(h==i) for h,x in enumerate(d,1))
                b = _trim(_dual(base,r))
                for upper,lhs in product(shifted_copies(p,base,a,theta),left):
                    delta = increments(a,d,i,upper)
                    t = tuple(r+x+y for x,y in zip(a,delta))+c
                    yield (_trim(a),b,c,_trim(d)),t,i,delta,upper,lhs


def input_arrows(p, r, theta, eta):
    """Specialize the strip calculation to one extra box on the right."""
    assert sum(theta) == sum(eta)+1
    for corners,t,i,delta,upper,lhs in strip_arrows(p,r,theta,eta):
        yield corners,t,i,delta.index(1)+1,upper,lhs


def output_counts(p, r, theta, eta):
    """Compute the corner-to-total counts starting at ordinary output tableaux."""
    first = tuple(r+x for x in _pad(theta,p))
    second = tuple(r+x for x in _pad(eta,p))
    f = sum(theta)-sum(eta)
    rect,marked = (r,)*p,(r+f,)+(r,)*(p-1)
    h,k = sum(first),sum(second)
    out = Counter()
    for t in shapes(h+p*r):
        if len(t)>2*p:
            continue
        for x,y in product(lr_rows(first,rect,t),lr_rows(second,marked,t)):
            w = inverse_rsk(row_reading(second)+y,row_reading(first)+x)
            corners = tuple(partition([i for i in group if (i>=k)==side])
                            for group in (w[:h],w[h:]) for side in (0,1))
            b,c = (_pad(corner,p) for corner in corners[1:3])
            if max(x-y for x,y in zip(b,c)) == f:
                out[corners,t] += 1
    return out
