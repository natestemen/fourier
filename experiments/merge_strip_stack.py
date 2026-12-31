"""Conjectural passage of a general third diagram through a top LR copy.

The separate generator decodes ordinary RSK from the four input couplings.
Only the proposed computation is intended for large inputs.
"""
from functools import lru_cache
from itertools import product
from typing import NamedTuple

from .box_channels import _dual, _inside, _pad, _trim
from .hecke_barrier import shapes
from .merge_crystal import inverse_rsk, row_reading
from .merge_strip import forward, inverse, weight
from .merge_strip_reference import (
    _combine, _companions, _label, _margins, _split, _unmarked,
)
from .streaming_induction import shape_of_word


class Case(NamedTuple):
    a: tuple
    d: tuple
    dp: tuple
    top: tuple
    companion: tuple
    total: tuple
    top_out: tuple
    last_steps: tuple


def stacked(a, dp, top, companion):
    """Pass one horizontal strip at a time, preserving the output at each cut."""
    gamma = a
    inner = dp
    steps = []
    for row in companion:
        if not row:
            break
        counts = weight((row,)+((),)*(len(inner)-1))
        after = tuple(x+y for x,y in zip(inner,counts))
        new, top = forward(gamma,after,inner,top)
        steps.extend(row_reading(tuple(x-y for x,y in zip(new,gamma)))[::-1])
        inner, gamma = after, new
    return gamma,top,tuple(steps)


def unstacked(gamma, d, out, steps, nu):
    """Undo the candidate without saving any intermediate tableau."""
    p = len(gamma)
    end = len(steps)
    recovered = []
    for size in reversed(nu):
        counts = weight((steps[end-size:end],)+((),)*(p-1))
        before = tuple(x-y for x,y in zip(gamma,counts))
        inner, out = inverse(before,d,gamma,out)
        recovered.append(row_reading(tuple(x-y for x,y in zip(d,inner))))
        gamma,d = before,inner
        end -= size
    return gamma,d,out,tuple(reversed(recovered))+((),)*(p-len(nu))


@lru_cache(None)
def _right_copy(b,d,margin,label,r):
    """Use simultaneous reversal to put d first, then the usual dual companion."""
    word = inverse_rsk(row_reading(margin),row_reading(b)+label)
    inverse = [0]*len(word)
    for i,z in enumerate(reversed(word)):
        inverse[len(word)-1-z] = i
    reversed_label = _label(tuple(inverse),sum(d))
    return _companions(d,b,margin,r)[reversed_label]


def reference(p,r,k,nu):
    """Exact full LR reconstruction with right carrier A followed by nu."""
    f = sum(nu)
    assert 0 < f <= k
    A = (r,)*p
    right = tuple(r+x for x in _pad(nu,p))
    carrier = row_reading(A)+row_reading(nu)
    tops,lefts = _margins(p,r,k),_margins(p,r,k-f)
    for d in _inside(p,r):
        c = _trim(_dual(d,r))
        bottom, = _split(c,_trim(d),A)
        for b in shapes(sum(c)+f):
            if len(b)>p:
                continue
            rights = _split(b,_trim(d),right,carrier)
            if not rights:
                continue
            dp = _dual(_pad(b,p),r)
            for a in shapes(sum(d)+k-f):
                if len(a)>p or any(x<y for x,y in zip(_pad(a,p),d)):
                    continue
                for S,R in product(tops,lefts):
                    for top,left,side in product(_split(a,b,S),_split(a,c,R),rights):
                        B = _companions(a,b,S,r)[top[0]]
                        L = _companions(a,c,R,r)[left[0]]
                        C = _right_copy(b,_trim(d),right,side[0],r)
                        P,Q = _combine(top,left,side,bottom)
                        gamma,out = _unmarked(Q,S,r)
                        assert _unmarked(P[:-f],R,r)==(_pad(a,p),L)
                        t = shape_of_word(P)
                        assert t==tuple(r+x for x in gamma)+c
                        yield Case(_pad(a,p),d,dp,B,C,t,out,P[-f:])
