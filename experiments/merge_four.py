"""Four horizontal margins. Only the small reference expands rows or tableaux."""

from itertools import accumulate, product
from typing import NamedTuple

from .box_channels import _dual, _inside, _pad, _trim
from .merge_crystal import row_reading
from .merge_strip_reference import _combine, _split


class Output(NamedTuple):
    total: tuple
    insertion: tuple
    recording: tuple
    sign: int


def _one_side(a, d, inner):
    result = [0]*len(a)
    carry = 0
    for i in reversed(range(len(a))):
        length = a[i]+d[i]-inner[i]+carry
        carry = max(0,length-inner[i-1]) if i else 0
        result[i] = length-carry
    return tuple(result)


def _recover(a, d, result):
    inner = []
    carry = 0
    for i, value in enumerate(result):
        bare = a[i]+d[i]-value-carry
        carry = max(0,result[i+1]-bare) if i+1<len(a) else 0
        inner.append(bare+carry)
    return tuple(inner)


def _shared(a,d,g,h):
    high = tuple(map(max,g,h))
    common = tuple(min(x,y)-z for x,y,z in zip(g,h,a))
    lower = tuple(min(l,w-v) for l,w,v in zip(common,d,high[1:]))+common[-1:]
    spill = tuple(x-y for x,y in zip(common,lower))
    return high, common, lower, spill


def forward(r, a, b, c, d):
    """Padded corner rows to padded T, two cut profiles and the RSK sign."""
    g,h = (_one_side(a,d,_dual(x,r)) for x in (b,c))
    high, _, lower, spill = _shared(a,d,g,h)
    upper = tuple(r+x+y for x,y in zip(high,(0,)+spill))
    bottom = tuple(r-x+y for x,y in zip(d,lower))[::-1]
    total = upper+bottom

    def profile(z):
        tail = tuple(accumulate(x-y for x,y in zip(reversed(z),reversed(d))))[::-1]
        return tuple(x+y for x,y in zip(tail+(0,),(0,)+spill))

    parity = sum(i*x for shape in (a,b,c,d,total) for i,x in enumerate(shape))
    return Output(total,profile(h),profile(g),(-1)**(parity%2))


def inverse(r, total, insertion, recording):
    """No search over admissible corners or LR copies."""
    p = len(total)//2
    upper = tuple(x-r for x in total[:p])
    low = _dual(total[p:],r)
    spill = tuple(max(0,x-y) for x,y in zip(upper[1:],low))+(0,)
    prev = (0,)+spill[:-1]

    def difference(z):
        return tuple(x-y for x,y in zip(z,z[1:]))

    u,v = difference(recording),difference(insertion)
    a = tuple(min(x,y)+w-z for x,y,w,z in zip(u,v,low,prev))
    d = tuple(w-max(x,y)-s for w,x,y,s in zip(upper,u,v,spill))

    def corner(diffs):
        result = tuple(x+t+s-z for x,t,s,z in zip(diffs,d,spill,prev))
        return _dual(_recover(a,d,result),r)

    return a,corner(u),corner(v),d


def predicted(r, a,b,c,d, u,v):
    """Random vertex formula for verification. The circuit skips the grid."""
    if u>v:
        return predicted(r,a,c,b,d,v,u)
    p = len(a)
    g,h = (_one_side(a,d,_dual(t,r)) for t in (b,c))
    if v==0:
        return _pad(a,2*p)
    if u==0:
        return _pad((r+sum(g[:v])-sum(d[:v]),)+(r,)*(v-1)+g[v:],2*p)
    high, common, lower, spill = _shared(a,d,g,h)
    M,F,C,E,D = ([0]+list(t)+[0]*p for t in
                 (high,high,lower,spill,d))
    for j, value in enumerate(common,2):
        F[j] += value
    result = []
    for j in range(1,2*p+1):
        i = u+v+1-j
        if j<=u:
            value = r+M[j]+E[j-1]-D[i]
        elif j<=v:
            value = r
            if j==u+1:
                value += sum(g[u:v])-sum(d[u:v])+E[u]
        else:
            value = F[j]+(r-D[i] if i>0 else 0)
            if j==v+1 and u<v:
                value += sum(F[u+1:v+1])-sum(g[u:v])-E[u]
            if j>v+1 and i>0:
                value += C[i]
        result.append(value)
    return tuple(result)


def decode_path(total,profile,r,child_extra):
    """Expand a cut profile into the actual row indices of a standard tableau."""
    p = len(total)//2
    prev = (r+profile[0],)+(r,)*(p-1)+(0,)*p
    result = list(row_reading(prev))
    for j in range(1,p+1):
        upper = total[:j]+((r+profile[j],)+(r,)*(p-1-j) if j<p else ())
        tail = total[2*p-j+1:]+(0,)*(p-j)
        middle = len(result)+r+(child_extra if j==1 else 0)-sum(upper)-sum(tail)
        current = upper+(middle,)+tail
        assert all(x>=y>=z for x,y,z in zip(current,prev,current[1:]+(0,)))
        for i in reversed(range(2*p)):
            result.extend([i+1]*(current[i]-prev[i]))
        prev = current
    assert prev==total
    return tuple(result)


def reference(p,r,top,left,bottom,right):
    """Independently assemble four ordinary Pieri copies and run RSK."""
    assert top+bottom==left+right

    def choices(a,d,extra):
        for y in product(*(range(1+min(extra,i-j))
                           for i,j in zip(d,d[1:]+(-extra,)))):
            if sum(y)!=extra:
                continue
            inner = tuple(q-w for q,w in zip(d,y))
            if inner[0]>r or any(x>i or x<l for i,x,l in zip(a,inner,a[1:]+(-extra,))):
                continue
            yield _dual(inner,r)

    for a,d in product(_inside(p,r+min(top,left)),_inside(p,r+min(bottom,right))):
        if sum(d)-sum(a)!=right-top or (p>1 and max(a[1],d[1])>r):
            continue
        for b,c in product(choices(a,d,right),choices(a,d,bottom)):
            legs = []
            for x,y,o in ((a,b,top),(a,c,left),(b,d,right),(c,d,bottom)):
                leg, = _split(_trim(x),_trim(y),(r+o,)+(r,)*(p-1))
                legs.append(leg)
            yield (a,b,c,d), _combine(*legs)
