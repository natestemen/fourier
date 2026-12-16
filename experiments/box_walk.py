"""Compact Fock coordinates for the single-box perturbation.

Corners are AC, AD, BC, BD. Paths are at A,B,C,D, in that order.
The reference enumerates amplitudes, not the gate schedule.
"""
from collections import defaultdict
from fractions import Fraction
from math import prod, sqrt
from typing import NamedTuple

if __package__:
    from .box_channels import inputs
else:
    from box_channels import inputs


class State(NamedTuple):
    corners: tuple
    marks: tuple
    paths: tuple


def _set(xs,i,v):
    return xs[:i]+(v,)+xs[i+1:]


def _triple(xs,i,j):
    return _set(_set(xs,i,xs[j]),j,xs[i])


def _dual(a,r):
    return tuple(r-j for j in reversed(a))


def step(a,i):
    """Signed row i from ±1 to ±p."""
    k = abs(i)-1
    return _set(a,k,a[k]+(1 if i>0 else -1))


def _dominant(a):
    return all(x>=y for x,y in zip(a,a[1:]))


def _walk(a,w):
    for u in w:
        a = step(a,u)
        assert _dominant(a)
    return a


def _dim_ratio(a,u):
    i = abs(u)-1
    x = a[i]-i
    s = 1 if u>0 else -1
    return prod(Fraction(x-y+j+s,x-y+j) for j,y in enumerate(a) if j!=i)


def _content(a,i):
    j = abs(i)-1
    return (a[j]-j) if i>0 else (1+j-a[j])


def pair_swap(a,u,v):
    """Rotate the two steps at a, in the normalized bending convention."""
    if u*v>0:
        z = 1/(_content(step(a,u),v)-_content(a,u))
        yield (u,v),z
        if abs(z)<1:
            yield (v,u),sqrt(1-z*z)
    elif u+v:
        yield (v,u),1.
    else:
        for j in range(1,len(a)+1):
            t = -j if u>0 else j
            if _dominant(step(a,t)):
                gap = _content(a,u)+_content(a,t)
                yield (t,-t),sqrt(_dim_ratio(a,u)*_dim_ratio(a,t))/gap


def move(a,w,i,j):
    """Move one tensor step from i to j by adjacent exchanges."""
    if i==j:
        yield w,1.
        return
    h = i if i<j else i-1
    for z,amp in pair_swap(_walk(a,w[:h]),w[h],w[h+1]):
        for v,x in move(a,w[:h]+z+w[h+2:],i+(1 if i<j else -1),j):
            yield v,x*amp


def initial(p,r):
    """All crossed input labels with zero marks and the four fundamental paths."""
    for k,x,e,o in inputs(p,r):
        z = tuple(a+(0,)*(p-len(a)) for a in (k,e,x,o))
        paths = []
        for i,j in ((0,1),(2,3),(0,2),(1,3)):
            base = _dual(z[i],r)
            u, = (t+1 for t in range(p) if base[t]!=z[j][t])
            assert step(base,u)==z[j]
            paths.append((u,))
        yield State(z,(),tuple(paths))


def _vertex(c,axis):
    return c[axis]+2*axis


def _incidence(a,c,axis,i):
    """First corner at vertex, target free position in the path, end to fuse."""
    first = 2*c[0] if axis==0 else c[1]
    loc = 1+sum(b[axis]==c[axis] for b in a.marks[:i])
    return first,loc,c[1-axis]==0


def _open(a,r,axis,i,c,u):
    """Unfuse corner row u, given the smaller corner already in a.corners."""
    p = len(a.corners[0])
    v = _vertex(c,axis)
    f,j,front = _incidence(a,c,axis,i)
    base = _dual(a.corners[f],r)
    w = a.paths[v]
    ext = (-(p+1-u),)+w if front else w+(-u,)
    for new,x in move(base,ext,0 if front else len(w),j):
        yield a._replace(paths=_set(a.paths,v,new)),x


def expose(a,r):
    """Remove one paired slot from the simultaneous symmetric power."""
    p = len(a.corners[0])
    n = sum(map(sum,a.corners))
    out = defaultdict(float)
    for h,z in enumerate(a.corners):
        c = divmod(h,2)
        for u in range(1,p+1):
            y = step(z,-u)
            if y[-1]<0 or not _dominant(y):
                continue
            mag = sqrt((p-_content(z,-u))*_dim_ratio(z,-u)/n)
            new = State(_set(a.corners,h,y),a.marks+(c,),a.paths)
            for mid,x in _open(new,r,0,len(a.marks),c,u):
                for final,yamp in _open(mid,r,1,len(a.marks),c,u):
                    out[final] += mag*x*yamp
    return dict(out)


def _merge(a,r,axis,i,c):
    """Fuse mark i at its axis into corner c and return path data, u, amplitude."""
    p = len(a.corners[0])
    f,j,front = _incidence(a,c,axis,i)
    base = _dual(a.corners[f],r)
    v = _vertex(c,axis)
    word = a.paths[v]
    for w,x in move(base,word,j,0 if front else len(word)-1):
        path = w[1:] if front else w[:-1]
        u = p+1+w[0] if front else -w[-1]
        yield _set(a.paths,v,path),u,x


def jm(a,r,axis=0,slot=0,*,group=None):
    """Sum of swaps of one loose half-slot with the old slots in one alphabet.

    Optional group=0 or 1 restricts the OLD slots to one opposite colour.
    """
    p = len(a.corners[0])
    colour = a.marks[slot][axis]
    out = defaultdict(float)
    for g in ((0,1) if group is None else (group,)):
        c = (colour,g) if axis==0 else (g,colour)
        d = _set(c,axis,1-colour)
        old,new = 2*c[0]+c[1],2*d[0]+d[1]
        v = _vertex(c,1-axis)
        for paths,i,amp in _merge(a,r,axis,slot,c):
            ci = _content(a.corners[old],i)
            # Diagonal block, then undo fusion on the original side.
            for z,x in _open(a._replace(paths=paths),r,axis,slot,c,i):
                out[z] += amp*ci*x
            # Off-diagonal. The opposite vertex now sees one extra +.
            ext = _set(a.corners,old,step(a.corners[old],i))
            base = _dual(ext[old if colour==0 else new],r)
            w = paths[v]
            edge = (p+1-i,)+w if colour==0 else w+(i,)
            for word,y in move(base,edge,0 if colour==0 else len(w),
                               len(w) if colour==0 else 0):
                j = word[-1] if colour==0 else p+1-word[0]
                cj = -_content(a.corners[new],-j)
                if p+cj==0:
                    continue
                cz = _set(ext,new,step(ext[new],-j))
                assert min(cz[new])>=0 and _dominant(cz[new])
                end = word[:-1] if colour==0 else word[1:]
                m = _set(a.marks,slot,_set(a.marks[slot],axis,1-colour))
                b = State(cz,m,_set(paths,v,end))
                for z,x in _open(b,r,axis,slot,d,j):
                    out[z] += amp*x*y*sqrt((p+ci)*(p+cj))
    return dict(out)


def swap(a,r,axis=0,i=0,j=1):
    """Swap the two loose slots on one alphabet only."""
    assert abs(i-j)==1
    i,j = min(i,j),max(i,j)
    c,d = a.marks[i],a.marks[j]
    if c[axis]!=d[axis]:
        m = _set(_set(a.marks,i,_set(c,axis,d[axis])),j,_set(d,axis,c[axis]))
        return {a._replace(marks=m):1.}
    v = _vertex(c,axis)
    f,k,_ = _incidence(a,c,axis,i)
    base = _dual(a.corners[f],r)
    return {a._replace(paths=_set(a.paths,v,w)):x for w,x in move(base,a.paths[v],k,k+1)}


def apply(op,superposition):
    out = defaultdict(float)
    for state,x in superposition.items():
        for z,y in op(state).items():
            out[z] += x*y
    return {z:x for z,x in out.items() if abs(x)>1e-13}


def cup(a,r,axis=0,slot=0,colour=0):
    """Project a sole exposed half-slot of given colour onto old determinant."""
    h = [j for j,c in enumerate(a.marks) if c[axis]==colour]
    if slot not in h:
        return {}
    if len(h)!=1:
        raise ValueError("cup expects exactly one mark at this vertex")
    v = colour+2*axis
    f = 2*colour if axis==0 else colour
    g = f+1 if axis==0 else f+2
    z = _dual(a.corners[f],r)
    if z!=a.corners[g]:
        return {}
    i,j = a.paths[v]
    assert i==-j and i>0
    amp = sqrt(_dim_ratio(z,i))/len(z)
    return {a._replace(paths=_set(a.paths,v,(k,-k))):amp*sqrt(_dim_ratio(z,k))
            for k in range(1,len(z)+1) if _dominant(step(z,k))}


def side_jm(a,r,axis=0,slot=0,group=0):
    """Swap with old positions in one same-side colour, restricted to that colour."""
    if a.marks[slot][axis]!=group:
        return {}
    c = a.marks[slot]
    out = defaultdict(float)
    for g in (0,1):
        h = _set(c,1-axis,g)
        old = 2*h[0]+h[1]
        for paths,i,amp in _merge(a,r,axis,slot,h):
            ci = _content(a.corners[old],i)
            for z,x in _open(a._replace(paths=paths),r,axis,slot,h,i):
                out[z] += amp*ci*x
    return dict(out)
