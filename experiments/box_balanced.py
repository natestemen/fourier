"""Dense small reference for the asymmetric marked Hahn construction.

No tensor words or large irreps are used here. A separate signed Young
comparison is in tests/test_box_balanced.py. All matrices enumerated below
are only for verification. See docs/qft/marks/box-balanced.md for the circuit.
"""
from collections import defaultdict
from functools import lru_cache
from itertools import product
from math import sqrt

import numpy as np

if __package__:
    from . import box_walk as walk
    from .box_channels import outputs
    from .box_decoder import labels, gram, scale2
    from .crossed_rectangles import Rectangles
else:
    import box_walk as walk
    from box_channels import outputs
    from box_decoder import labels, gram, scale2
    from crossed_rectangles import Rectangles


def _cup(a, r, vertex):
    i,j = a.paths[vertex]
    z = walk._dual(a.corners[(0,2,0,1)[vertex]], r)
    assert i == -j
    return sqrt(walk._dim_ratio(z,i)/len(z))


def _expose_colour(a,r,colour):
    # Only expose the requested colour. A previously projected left slot
    # is already erased, so the other vertex has no external mark there.
    p = len(a.corners[0])
    n = sum(map(sum,a.corners))
    for j in range(2):
        h = 2*colour+j
        c = colour,j
        z = a.corners[h]
        for u in range(1,p+1):
            y = walk.step(z,-u)
            if y[-1]<0 or not walk._dominant(y):
                continue
            f = sqrt((p-walk._content(z,-u))*walk._dim_ratio(z,-u)/n)
            v = walk.State(walk._set(a.corners,h,y),a.marks+(c,),a.paths)
            for mid,x in walk._open(v,r,0,len(a.marks),c,u):
                for final,w in walk._open(mid,r,1,len(a.marks),c,u):
                    yield final,f*x*w


def peel(a, r, colour):
    """Asymmetric step with the left cup removed and the right mark retained."""
    p = len(a.corners[0])
    m = sum(map(sum,a.corners))
    amp = sqrt((p+r)/(m*p))
    out = defaultdict(float)
    for b,w in _expose_colour(a,r,colour):
        if b.marks[-1][0]!=colour or walk._dual(b.corners[2*colour],r)!=b.corners[2*colour+1]:
            continue
        paths = walk._set(b.paths,colour,())
        out[b._replace(paths=paths)] += w*_cup(b,r,colour)/amp
    return dict(out)


def _seed(corners, r):
    p = len(corners[0])
    # Exposure was y, then x. Neither old left path has any steps left.
    for i,j in product(range(1,p+1),repeat=2):
        paths = ((),(),(i,-i),(j,-j))
        a = walk.State(corners,((1,1),(0,0)),paths)
        if all(walk._dominant(walk.step(corners[k+2],u)) for k,u in enumerate((i,j))):
            yield a,_cup(a,r,2)*_cup(a,r,3)


def _old2(a,r):
    # y is first in the stored (bent) order. x may also have colour B.
    if a.marks[0][1]!=1:
        return {}
    i,j,*rest = a.paths[3]
    if i!=-j:
        return {}
    z = walk._dual(a.corners[1],r)
    return {a._replace(paths=walk._set(a.paths,3,(k,-k,*rest))):
            sqrt(walk._dim_ratio(z,i)*walk._dim_ratio(z,k))/len(z)
            for k in range(1,len(z)+1) if walk._dominant(walk.step(z,k))}


def _make_arrays(p,r):
    initial = list(walk.initial(p,r))
    @lru_cache(maxsize=None)
    def second(a):
        return peel(a,r,0)
    first = [peel(a,r,1) for a in initial]
    both = [walk.apply(second,v) for v in first]
    rect = Rectangles(r,r,r,r,p)
    raw = []
    for x in rect.subsets():
        c = rect.incoming(x)
        corners = tuple(t+(0,)*(p-len(t)) for t in c)
        raw.append(dict(_seed(corners,r)))
    def columns(basis,states):
        result = np.zeros((len(basis),len(states)))
        for j,v in enumerate(states):
            for key,amp in v.items():
                result[basis[key],j] = amp
        return result
    def frame(states):
        return dict.fromkeys(t for v in states for t in v)
    f1 = columns({t:i for i,t in enumerate(frame(first))},first)
    assert np.linalg.norm(f1.T@f1-np.eye(len(first)))<1e-10
    basis = list(frame(raw+both))
    seen = set(basis)
    matrices = [[],[],[],[]]
    for a in basis:
        blocks = (walk.jm(a,r,1,1),walk.jm(a,r,1,0),walk.swap(a,r,1),
                  _old2(a,r))
        for mat,block in zip(matrices,blocks,strict=True):
            mat.append(block)
            for z,v in block.items():
                if abs(v)>1e-14 and z not in seen:
                    basis.append(z)
                    seen.add(z)
    index = {key:i for i,key in enumerate(basis)}
    x,y,s,b = (columns(index,x) for x in matrices)
    h = columns(index,raw) @ rect.matrix().T
    anc = {rect.outgoing(x):v for x,v in zip(rect.subsets(),h.T,strict=True)}
    return initial,columns(index,both),anc,x,y+s,s,b


def _projector(a):
    w,v = np.linalg.eigh(a)
    z = w.round().astype(int)
    assert np.max(abs(w-z))<1e-9
    return {k:v[:,z==k] for k in set(z)}


def _projection(basis,v):
    return basis @ (basis.T@v)


def _power(g,s):
    w,v = np.linalg.eigh(g)
    return (v * w**s) @ v.T


def contents(p,r,t):
    nu,orders = labels(p,r,t)
    z = nu+(0,)*(2*p-len(nu))
    return tuple((z[i]-i,z[j]-j+int(i==j)) for i,j in orders)


def balanced(p,r):
    """Return the polar-gauge inverse transposed into ordinary K orientation."""
    ins,d,anc,j1,j2,swap,old2 = _make_arrays(p,r)
    n = len(ins)
    assert np.linalg.norm(d.T@d-np.eye(n))<1e-10
    assert np.linalg.norm(j1@j2-j2@j1)<1e-10
    assert np.linalg.norm(old2@old2-old2)<1e-10
    assert np.linalg.norm(old2@j1-j1@old2)<1e-10
    px,py = _projector(j1),_projector(j2)
    rows = []
    for t,k in outputs(p,r):
        nu,_ = labels(p,r,t)
        order = contents(p,r,t)
        g = gram(p,r,t)
        f = float(scale2(p,r,t))
        projected = []
        for i,(x,y) in enumerate(order):
            u = _projection(px[x],anc[nu])
            assert np.linalg.norm(old2@u-u)<1e-11
            v = _projection(py[y],u)
            assert abs(v@v-f*g[i,i])<1e-10
            projected.append(v)
        # M[:,s,t'] is the right projected column t' transported to path s.
        m = np.zeros((len(d),k,k))
        for s,t0 in product(range(k),repeat=2):
            v = projected[t0]
            if s!=t0:
                x,y = order[s]
                v = _projection(px[x],swap@v)/sqrt(1-1/(y-x)**2)
            m[:,s,t0] = v/sqrt(f)
        for s in range(k):
            assert np.linalg.norm(m[:,s].T @ m[:,s]-g)<1e-10
        inv = _power(g,-.5)
        for a,b in product(range(k),repeat=2):
            vec = np.einsum('ist,s,t->i',m,inv[:,a],inv[:,b])
            rows.append(((t,a,b),vec @ d))
    return tuple(ins),tuple(key for key,_ in rows),np.stack([v for _,v in rows])


def young_reference(p,r,ins,outs):
    """Full signed comparison. The physical construction never calls this."""
    if __package__:
        from . import square_recoupling as sr
        from .box_decoder import young_overlap
        from .box_channels import margin
    else:
        import square_recoupling as sr
        from box_decoder import young_overlap
        from box_channels import margin

    rho = margin(p,r)
    def coupled(x,y):
        idx = sr._cat((),x,rho).reshape(sr.dim(x),-1)[0]
        out = np.zeros(sr.dim(rho))
        out[idx] = sr.subduction(x,y,rho)[0][:,0]
        return out
    @lru_cache(maxsize=None)
    def flip(x,y):
        perm = tuple(range(sum(y),sum(rho)))+tuple(range(sum(y)))
        val = coupled(y,x) @ sr.action((),rho,perm) @ coupled(x,y)
        assert abs(abs(val)-1)<1e-10
        return round(val)

    old,keys,matrix = sr.kernel(*(rho,)*4)
    cols,sign = [],[]
    for state in ins:
        k,e,x,o = (tuple(filter(bool,z)) for z in state.corners)
        cols.append(old.index(sr.Input(k,x,e,o,0,0,0,0)))
        sign.append(flip(k,e)*flip(k,x) if k==o else 1)
    matrix = matrix[:,cols]*np.array(sign)
    result = []
    for t in dict.fromkeys(o[0] for o in outs):
        a = young_overlap(p,r,t)
        rotation = _power(a@a.T,-.5) @ a
        result.extend(np.kron(rotation,rotation) @ matrix[[i for i,j in enumerate(keys) if j.t==t]])
    return np.array(result)


def path_filter(spec,seed,c):
    """Simulate exact kernel transport on a spectral distribution.

    Matrix-free at log-spaced scales, with a direct comparison to the
    normalized target projection. Seed amplitudes may have either sign.
    """
    h = np.asarray(spec)-c
    t = 2**int(np.ceil(np.log2(max(1,max(abs(h))))))
    prev = np.stack([np.zeros_like(seed),seed])
    overlaps = []
    while t>=1:
        vec = np.stack([h*seed,t*seed])/(h*h+t*t)
        vec /= np.linalg.norm(vec)
        overlaps.append(np.sum(vec*prev))
        prev = vec
        t //= 2
    out = np.where(h==0,prev[1],0.)
    mag = np.linalg.norm(out)
    return out/mag, overlaps, mag


def premix(g,order):
    """Copy-to-path contraction including the last swap and path erasure."""
    k = len(g)
    inv = _power(g,-.5)
    u = np.kron(inv,inv)
    for s,t in product(range(k),repeat=2):
        a,b = order[t]
        h = 1. if s==t else sqrt(1-1/(a-b)**2)
        u[s*k+t] *= sqrt(k*g[t,t])/h
    return np.sin(np.pi/130)*u
