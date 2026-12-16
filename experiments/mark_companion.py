"""Two marked factors. The companion rectangle carries one defining mark."""
from functools import lru_cache
from math import sqrt

import numpy as np

if __package__:
    from . import mark_transport as mt
else:
    import mark_transport as mt


def ends(p, r, t):
    """Upper and truncated reflected lower diagrams, plus seam flag."""
    if len(t) > 2*p:
        return None
    z = t+(0,)*(2*p-len(t))
    gamma = tuple(x-r for x in z[:p])
    lam = tuple(r-x for x in reversed(z[p:]))
    if lam[-1] < -1 or any(x < 0 for x in lam[:-1]):
        return None
    mu = tuple(max(0, x) for x in lam)
    if any(g < m for g,m in zip(gamma,mu,strict=True)):
        return None
    return mt._trim(gamma),mt._trim(mu),lam[-1] == -1


def parents(p, r, t):
    for i,x in enumerate(t):
        if i+1 < len(t) and x == t[i+1]:
            continue
        old = mt._trim(t[:i]+(x-1,)+t[i+1:])
        if ends(p,r,old) is not None:
            yield x-i-1,old


@lru_cache(maxsize=512)
def model(p, r, t):
    info = ends(p,r,t)
    if info is None:
        raise ValueError("incompatible endpoint")
    k = sum(t)-2*p*r
    if k == 0:
        return mt.model(p,r,t)
    c = r-p
    seam = info[-1]
    # Keep every rectangular predecessor, including paths not used as seeds.
    blocks = []
    for u,old in parents(p,r,t):
        child = (mt.model if seam and u == c else model)(p,r,old)
        blocks.append((u,child))
    paths = tuple(w+(u,) for u,child in blocks for w in child.paths)
    used = [(u,child) for u,child in blocks if (u == c if seam else u > c)]
    top = tuple(w+(u,) for u,child in used for w in child.top)
    swaps = tuple(mt._swap(paths,i) for i in range(k-1))
    first = mt._first(paths,p,r)
    a = first
    for s in swaps:
        a = s @ a @ s+s
    d = np.diag([2*p+w[-1] for w in paths])
    if seam or k == 1:
        # Insert the B mark last (or first if the endpoint is ordinary).
        last = d-a
    else:
        # Remove (x_1 x_k) from A plus all previous marks.
        flip = swaps[0]
        for s in swaps[1:]:
            flip = s @ flip @ s
        last = a-flip
    source = np.zeros((len(paths),len(top)))
    factors = []
    i,j = 0,0
    for u,child in blocks:
        n,h = len(child.paths),len(child.top)
        if (u == c if seam else u > c):
            source[i:i+n,j:j+h] = child.frame
            factors.extend([1/sqrt(2*p+u)]*h)
            j += h
        i += n
    local = (mt.positive_root(last) @ source)*factors
    return mt.Model(paths,top,swaps,first,last,source,local,mt.polar(local),None)


def main_generators(p,r,t):
    data = model(p,r,t)
    generators = data.swaps[:-1] if ends(p,r,t)[-1] else data.swaps[1:]
    return tuple(data.frame.T @ op @ data.frame for op in generators)


def dense_projector(p,r,t):
    """Check with one direct permutation of the whole [T/A] suffix."""
    if __package__:
        from . import square_recoupling as sr
    else:
        import square_recoupling as sr
    data = model(p,r,t)
    seam = ends(p,r,t)[-1]
    a = (r,)*p
    n = p*r
    k = sum(t)-2*n
    basis = sr.words(a,t)
    pos = {w:i for i,w in enumerate(basis)}
    embed = np.zeros((len(basis),len(data.paths)))
    for j,w in enumerate(data.paths):
        z = list(t)
        order = []
        for u in reversed(w):
            i = next(i for i,x in enumerate(z) if x-1-i == u)
            z[i] -= 1
            order.append(i+1)
        nu = mt._trim(z)
        line, = sr.subduction(a,a,nu)
        for prefix,x in zip(sr.words(a,nu),line[:,0],strict=True):
            embed[pos[prefix+tuple(reversed(order))],j] = x
    jb = np.zeros((len(basis),len(basis)))
    for g in sr.generators(a,t)[:n]:
        jb = g @ jb @ g + g
    first = np.diag([w[0]+p for w in data.paths])-embed.T @ jb @ embed
    signs = np.zeros(len(first))
    # Marks' swaps preserve ancestor signs. Nonzero first-flips relate them.
    graph = np.abs(first)
    for g in data.swaps:
        graph += abs(g)
    for j in range(len(signs)):
        if signs[j]:
            continue
        signs[j] = 1
        todo = [j]
        while todo:
            x = todo.pop()
            for y in np.flatnonzero(graph[x] > 1e-8):
                if x == y:
                    continue
                sy = signs[x]*(-1 if first[x,y] < -1e-8 else 1)
                if signs[y]:
                    assert signs[y] == sy
                else:
                    signs[y] = sy
                    todo.append(y)
    embed *= signs
    # Select the legal A-growth and the B+box summand independently.
    jb1 = embed.T @ jb @ embed
    if seam:
        for g in data.swaps:
            jb1 = g @ jb1 @ g
    bproj = (jb1+p*np.eye(len(first)))/(p+r)
    perm = (tuple(range(n,n+k-1))+tuple(range(n))+(n+k-1,) if seam
            else tuple(range(n+1,n+k))+tuple(range(n+1)))
    permuted = sr.action(a,t,perm).T @ embed
    selected = permuted[[all(i <= p for i in w[:k-1]) for w in basis]]
    return (selected.T @ selected) @ bproj
