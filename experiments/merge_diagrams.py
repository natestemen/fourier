"""Two unrestricted added diagrams and two rectangular margins in crossed RSK."""
from itertools import product
import numpy as np
from .merge_crystal import lr_rows, row_reading, inverse_rsk, shapes_grid, partition
from .box_channels import _pad, _trim, _dual


def companion(p, marks, rows):
    """Rows of the LR companion, from a standardized skew LR tableau."""
    cuts = [sum(marks[:i]) for i in range(p+1)]
    return tuple(tuple(sorted(rows[lo:hi])) for lo,hi in zip(cuts,cuts[1:]))


def copies(p,d,a,marks):
    return tuple(companion(p,marks,w) for w in lr_rows(_trim(d),marks,_trim(a)))


def interval(tableau,start,end):
    """Shape of the subword in [start,end], by standardization."""
    pairs = [(x,t) for t,x in enumerate(x for row in tableau[::-1]
                                        for x in row if start<=x<=end)]
    lookup = {key:i for i,key in enumerate(sorted(pairs))}
    return partition([lookup[x] for x in pairs])


def formula(p,r,a,d,left,right):
    """Return the full southeast patch. left and right are the two incoming companions."""
    z = np.zeros((p+1,p+1,2*p),int)
    for u,v in product(range(p+1),repeat=2):
        lo,hi = sorted((u,v))
        mid = _pad(interval(left if v>=u else right,lo+1,hi),hi-lo)
        for k in range(1,2*p+1):
            z[u,v,k-1] = ((a+(0,)*p)[k-1] if k>u+v else
                          r+mid[k-lo-1] if lo<k<=hi else
                          r+(a+(0,)*p)[k-1]- (d+(0,)*p)[u+v-k])
    return z


def arrows(p,r,d,a,marks1,marks2):
    """From independent output tableaux, compute the actual RSK diagram and all corners."""
    t = tuple(r+x for x in a)+_trim(_dual(d,r))
    A = (r,)*p

    def labels(mu):
        first = tuple(r+x for x in _pad(mu,p))
        return [row_reading(first)+q for q in lr_rows(first,A,t)]

    h = p*r+sum(marks1)
    assert sum(marks1)==sum(marks2)
    alph = [row_reading(tuple(r+x for x in _pad(mu,p)))+
            tuple(i+p for i in row_reading(A)) for mu in (marks1,marks2)]
    for ins,rec in product(labels(marks1),labels(marks2)):
        w = inverse_rsk(ins,rec)
        corners = tuple(partition([i for i in group if (i>=h)==j])
                        for group in (w[:h],w[h:]) for j in (0,1))
        tab = np.zeros((2*p,2*p),int)
        for i,x in enumerate(w):
            tab[alph[1][i]-1,alph[0][x]-1]+=1
        yield corners,shapes_grid(tab)[p:,p:,:-1]
