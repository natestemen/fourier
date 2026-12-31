"""A horizontal third margin via one insertion row with compressed preload.

The classical reference uses data-dependent indexing. The sorted-scan
construction in the note gives the bounded-arity gate count.
"""
from bisect import bisect_left, bisect_right
from collections import Counter
from itertools import accumulate

from .box_channels import _dual, _trim


def insert_row(preload, requests):
    """Ordinary strict bumps. Sorted (value, multiplicity) preload, no appends."""
    labels = [x for x, _ in preload]
    ends = list(accumulate(c for _, c in preload))
    requests = tuple(requests)

    def before(value):
        i = bisect_right(labels, value)
        return ends[i-1] if i else 0

    slots = [before(value)+1 for value in requests]

    def propagate(order):
        if len(order) < 2:
            return
        mid = len(order)//2
        lo,hi = order[:mid], order[mid:]
        propagate(lo)
        best = 0
        for i, upper in sorted([(i,False) for i in lo]+[(i,True) for i in hi]):
            if upper:
                slots[i] = max(slots[i],best+1)
            else:
                best = max(best,slots[i])
        propagate(hi)

    propagate(sorted(range(len(slots)), key=lambda i: (requests[i],i)))
    answer = [None]*len(slots)
    previous = None
    for slot, i in sorted((slot,i) for i,slot in enumerate(slots)):
        if slot != previous:
            owner = labels[bisect_left(ends,slot)]
        answer[i] = owner
        previous, owner = slot, requests[i]
    return tuple(answer)


def weight(tableau):
    counts = Counter(v for row in tableau for v in row)
    return tuple(counts[i] for i in range(1,len(tableau)+1))


def _rows(tableau, word):
    result = []
    start = 0
    for row in tableau:
        result.append(tuple(word[start:start+len(row)]))
        start += len(row)
    return tuple(result)


def forward(a, d, dp, top):
    """From a / dp to gamma / d. All shapes padded to p rows."""
    p = len(a)
    k = sum(map(len,top))
    preload = [(-i, dp[i-2]-d[i-1]) for i in range(p,1,-1)] + [(-1,k)]
    bumps = insert_row(preload,(-i-1 for row in top for i in reversed(row)))
    out = tuple(tuple(-v for v in reversed(row)) for row in _rows(top,bumps))
    gamma = tuple(x+y for x,y in zip(d,weight(out)))
    return gamma,out


def inverse(a, d, gamma, out):
    """Undo both the change of inner shape and every copy movement."""
    p = len(a)
    k = sum(map(len,out))
    preload = [(i,a[i-2]-gamma[i-1]) for i in range(2,p+1)]+[(p+1,k)]
    bumps = insert_row(preload,(j for row in reversed(out) for j in row))
    top = tuple(reversed(_rows(out[::-1],tuple(v-1 for v in bumps))))
    dp = tuple(x-y for x,y in zip(a,weight(top)))
    return dp,top


def route(r, a, d, dp, top, left):
    """Total shape, two compact copies and the sign of the classical arrow."""
    gamma,out = forward(a,d,dp,top)
    c,b = _dual(d,r),_dual(dp,r)
    t = tuple(r+x for x in gamma)+_trim(c)
    # Four rectangular contributions cancel and the right strip has N=0.
    parity = sum(i*x for shape in (a,b,c,d,t,tuple(map(len,top)),tuple(map(len,left)))
                 for i,x in enumerate(shape))
    return t,out,(a,left),(-1)**(parity%2)


def capacity_trace(d, dp, top):
    """Slow row-by-row model. Emit cumulative upper weights and vacancies used."""
    lam = list(dp)
    y = [x-z for x,z in zip(d,dp)]
    for row in top:
        old = [x+z for x,z in zip(lam,y)]
        prev = lam.copy()
        for i in row:
            lam[i-1] += 1
        for i in reversed(range(1,len(d))):
            overflow = max(0, y[i]+lam[i]-prev[i-1])
            y[i] -= overflow
            y[i-1] += overflow
        new = tuple(x+z for x,z in zip(lam,y))
        word = tuple(i for i,(x,z) in enumerate(zip(new,old),1) for _ in range(x-z))
        yield new,word
