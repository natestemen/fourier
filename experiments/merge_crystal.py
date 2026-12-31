"""Classical large-coupling crossed permutation in a last-box basis."""
from bisect import bisect_left
from functools import lru_cache
from itertools import product

from .box_channels import margin, outputs
from .merge_gauge import rsk
from .streaming_induction import shape_of_word


def inverse_rsk(p, q):
    """Zero-based word from the two one-based row-index sequences."""
    rows = [[] for _ in range(max(p, default=0))]
    for t,i in enumerate(p):
        rows[i-1].append(t)
    result = []
    for i in reversed(q):
        t = rows[i-1].pop()
        for j in reversed(range(i-1)):
            k = bisect_left(rows[j], t)-1
            assert k >= 0
            rows[j][k], t = t, rows[j][k]
        result.append(t)
    return tuple(reversed(result))


def row_reading(a):
    return tuple(i+1 for i,k in enumerate(a) for _ in range(k))


@lru_cache(None)
def lr_rows(a,b,t):
    """Exhaustive LR test. Return the standardized row-reading suffixes."""
    if sum(t) != sum(a)+sum(b) or len(a)>len(t):
        return ()
    a = a+(0,)*(len(t)-len(a))
    if any(i>j for i,j in zip(a,t)):
        return ()
    cells = [(i,j) for i,x in enumerate(t) for j in reversed(range(a[i],x))]
    labels, used = {}, [0]*len(b)
    def visit(k):
        if k == len(cells):
            yield tuple(i+1 for i,j in sorted(cells, key=lambda c:(labels[c],c[1])))
            return
        i,j = cells[k]
        lo = labels.get((i-1,j),-1)+1
        hi = labels.get((i,j+1),len(b)-1)+1
        for z in range(lo,hi):
            if used[z] == b[z] or z and used[z] == used[z-1]:
                continue
            labels[i,j] = z
            used[z] += 1
            yield from visit(k+1)
            used[z] -= 1
            del labels[i,j]
    return tuple(visit(0))


def labels(p,r,t):
    a = margin(p,r)
    for i,k in enumerate(t):
        if i+1 < len(t) and k == t[i+1]:
            continue
        u = tuple(x-(j==i) for j,x in enumerate(t) if x>1 or i!=j)
        for z in lr_rows(a,(r,)*p,u):
            from .vacuum_coherence import rectify
            path = row_reading(a)+z+(i+1,)
            suffix = [(h-1,path[:j].count(h)) for j,h in enumerate(path) if j>=sum(a)]
            if rectify(a,suffix) == row_reading((r,)*p)+(1,):
                yield i+1,path


def partition(word):
    w = sorted(word)
    return shape_of_word(rsk(tuple(w.index(i) for i in word))[0])


def corners(word):
    n = len(word)//2
    return tuple(partition([i for i in u if (i>=n)==j])
                 for u in (word[:n],word[n:]) for j in (0,1))


def reference(p,r):
    for t,mult in outputs(p,r):
        items = tuple(labels(p,r,t))
        assert len(items)==mult,(t,items)
        for (i,a),(j,b) in product(items, repeat=2):
            w = inverse_rsk(a,b)
            yield corners(w), (t,i,j)


def marked(p, r, inp):
    """Four marked margins to (parent, value last row, position last row)."""
    def dual(a):
        return tuple(r-v for v in reversed(a))

    def step(a, *rows):
        return tuple(v+rows.count(h) for h,v in enumerate(a))

    def mark(a,b):
        return next(t for t in range(p) if a[t] != b[t])

    a,b,c,d = (tuple(k)+(0,)*(p-len(k)) for k in inp[:4])
    if a != d:
        low = dual(b)
        i,j = mark(a,low), mark(d,low)
        top = step(low,i,j)
        x = y = j
    else:
        u,v = mark(a,dual(b)), mark(a,dual(c))
        i,j = a.index(a[u]), a.index(a[v])
        if i != j:
            low, top = a, step(a,i,j)
            x,y = i,j
        elif i != u:
            low, top = a, step(a,i,i+1)
            x = y = i+1
        else:
            low, top = dual(b), step(a,i)
            x = y = i if a[i] else p
    t = tuple(r+w for w in top)+tuple(w for w in dual(low) if w)
    return t, x+1, y+1


def radial_matrix(p,r,inp):
    import numpy as np
    out=np.zeros((2*p,2*p),dtype=int)
    a,b,c,d = (k+(0,)*(2*p+1-len(k)) for k in inp[:4])
    for i,j in product(range(p),repeat=2):
        out[p-1-i,p-1-j]=a[i+j]-a[i+j+1]
        out[p+i,p+j]=d[i+j]-d[i+j+1]
    for i in range(p):
        out[i,2*p-1-i]=b[i]
        out[2*p-1-i,i]=c[i]
    return out


def shapes_grid(mat):
    import numpy as np
    n=len(mat)
    z=np.zeros((n+1,n+1,n+1),dtype=int)
    for i,j in product(range(n),repeat=2):
        v,w=z[i+1,j],z[i,j+1]
        z[i+1,j+1]=np.maximum(v,w)
        z[i+1,j+1,0]+=mat[i,j]
        z[i+1,j+1,1:]+=np.minimum(v,w)[:-1]-z[i,j,:-1]
    return z


def decode(p, r, output):
    """Inverse scan on the valid T and last-box pair."""
    t, x, y = output
    upper = tuple(t[i]-r for i in range(p))
    lower = tuple(r-t[2*p-1-i] if 2*p-1-i < len(t) else r for i in range(p))
    i, j = [s for s in range(p) for _ in range(upper[s]-lower[s])]

    def dual(shape):
        return tuple(r-h for h in reversed(shape))

    def step(row):
        return tuple(h+(k==row) for k,h in enumerate(lower))

    def tagged(row):
        end = max(k for k,h in enumerate(lower) if h==lower[row])
        return dual(tuple(h-(k==end) for k,h in enumerate(lower)))

    if i == j:
        a = d = step(i)
        b = c = dual(lower)
    elif lower[j] == lower[j-1]:
        a = d = lower
        b = c = tagged(i)
    elif x == y:
        a = step(i if x==j+1 else j)
        d = step(x-1)
        b = c = dual(lower)
    else:
        a = d = lower
        b, c = tagged(x-1), tagged(y-1)
    return tuple(tuple(filter(bool,k)) for k in (a,b,c,d))


def predicted_vertex(p,r,inp,u,v):
    """Closed form on the southeast quadrant. The actual circuit skips the grid."""
    import numpy as np
    a,b,c,d = (k+(0,)*(p-len(k)) for k in inp[:4])

    def dual(t):
        return tuple(r-x for x in reversed(t))

    base = a if a==d else dual(b)
    lo,hi = sorted((u,v))

    def w(k):
        return base[k-1] if k<=p else 0

    def position(t,s):
        return next(k+1 for k,(x,y) in enumerate(zip(t,s)) if x!=y)

    z = np.array([w(k) if k>u+v else r if lo<k<=hi else r+w(k)-w(u+v+1-k)
                  for k in range(1,2*p+1)])

    def add(k, change=1):
        if k>0:
            z[k-1] += change

    if a!=d:
        i,j = position(a,base),position(d,base)
        add(i if hi<i else min(lo+1,i))
        if hi<j:
            add(u+v+1-j,-1)
        elif lo>=j:
            add(j)
    else:
        m,n = position(a,dual(b)),position(a,dual(c))
        i,j = a.index(a[m-1])+1,a.index(a[n-1])+1
        if n==m and lo>=m:
            add(i)
            add(i+1 if i!=m else u+v+1-m)
        else:
            if v>=m:
                add(min(u+1,i))
            if u>=n:
                add(min(v+1,j))
    return z
