"""One-Hahn network for the full crossed (2,1^(p-1)) block.

Dense comparison builds both frames by columns. The circuit in docs/qft/marks/box-hook.md
runs the first frame backwards, so it never enumerates tables or final shapes.
Working shapes in the two frames are conjugated, with margin (p,1).
"""
from collections import defaultdict
from functools import lru_cache
from itertools import product
from math import sqrt

import numpy as np

if __package__:
    from .hahn_circuit import Lattice, hahn_matrix
    from .pieri_stream import (add_row, contains, difference, fused_block,
                               removable_rows, remove_row, strip, transpose)
else:
    from hahn_circuit import Lattice, hahn_matrix
    from pieri_stream import (add_row, contains, difference, fused_block,
                              removable_rows, remove_row, strip, transpose)


def _row(n):
    return (n,) if n else ()


def tables(p):
    """Fill the singleton rows, then remaining singleton columns and a 2x2."""
    if p < 1:
        raise ValueError("positive height required")
    for x, y in product(range(4), repeat=2):
        slack = [p, p, 1, 1]
        slack[x] -= 1
        slack[y] -= 1
        if min(slack) < 0:
            continue
        for marks in product(range(2), repeat=sum(slack[2:])):
            a = [[0]*4 for _ in range(4)]
            a[2][x] = a[3][y] = 1
            for i,j in zip(marks, (j for j in (2,3) if slack[j]), strict=True):
                a[i][j] = 1
            u,v = [p-sum(row) for row in a[:2]]
            for z in range(max(0,slack[0]-v),min(u,slack[0])+1):
                a[0][:2] = z,u-z
                a[1][:2] = slack[0]-z,v-slack[0]+z
                yield tuple(tuple(r) for r in a)


@lru_cache(maxsize=128)
def _hahn(r,s,a,b):
    lattice = Lattice(r,s,a,b)
    return lattice.shift, hahn_matrix(lattice)


def _cross(r,s,a,b,k):
    """Return all (T, amplitude) for a simple node, specified by kappa.

    Every LR index at these nodes is unique. Alpha and beta are last children.
    """
    if not a or not b:
        yield (s if not a else r), 1.
        return
    if max(map(len, (r,s,a,b))) <= 1:
        u,h = _hahn(*map(sum,(r,s,a,b)))
        n = sum(r)+sum(b)
        for y,val in enumerate(h[:,sum(k)-u]):
            yield tuple(t for t in (n-y,y) if t), val
        return
    if a != (1,):
        assert b == (1,)
        r,s,a,b = s,r,b,a
    # Hook versus row during refinement. The non-row beta determines T.
    if len(b)>1:
        assert len(s)==1 and b[1:]==(1,) and len(r)<=1
        yield s+(1,), 1.
    elif not contains(s,r):
        # Unique old letter outside S, forced to pass the incoming row.
        i = next(i for i,x in enumerate(r,1) if i>len(k) or k[i-1]<x)
        yield add_row(s,i), 1.
    else:
        rows,cols,mat = fused_block(r,s,1)
        old = 0 if r==k else next(i for i,x in enumerate(r,1)
                                   if i>len(k) or k[i-1]<x)
        for i,c in zip(rows,mat[:,cols.index(old)],strict=True):
            yield add_row(s,i), c


def _frame(table, grouped):
    # 0,1 are the two big rows and 2,3 the marked singletons.
    tree = {4:(0,2), 5:(1,3), 6:(4,5)} if grouped else {4:(0,1), 5:(4,2), 6:(5,3)}
    leaves = {i:(i,) for i in range(4)}
    for i,(a,b) in tree.items():
        leaves[i] = leaves[a]+leaves[b]
    d = {(i,j):_row(sum(table[x][y] for x in leaves[i] for y in leaves[j]))
         for i,j in product(leaves,repeat=2) if i<4 or j<4}
    live = [(d,1.)]
    for i,(u,v) in tree.items():
        for j,(w,z) in tree.items():
            if grouped and (i,j)==(6,6):
                continue
            after = []
            for d,coeff in live:
                params = d[i,w],d[u,j],d[v,j],d[i,z],d[u,w]
                for t,a in _cross(*params):
                    if a:
                        after.append(({**d,(i,j):t}, coeff*a))
            live = after
    for d,a in live:
        if grouped:
            if all(d[i,j]==(sum(table[0]),1) for i,j in ((4,6),(5,6),(6,4),(6,5))):
                yield (d[4,4],d[5,4],d[4,5],d[5,5]),a
        else:
            yield (d[6,6], (d[4,6],d[5,6]), (d[6,4],d[6,5])),a


def chains(p,t):
    """At most twelve paths (AB, ABx) for each fixed total t."""
    return tuple(sorted((l,m) for i in removable_rows(t) for m in (remove_row(t,i),)
                        for j in removable_rows(m) for l in (remove_row(m,j),)
                        if strip((p,),l,1)))


def projectors(p,t):
    """Independent tests for the two hook constraints in A,B,x,y order."""
    path = chains(p,t)
    n = len(path)
    swap = np.zeros((n,n))
    b_sym = np.zeros((n,n))
    weights = np.zeros(n)
    jm = np.zeros(n)
    for i,(l,m) in enumerate(path):
        x, = difference(l,m)
        y, = difference(m,t)
        jm[i] = x
        swap[i,i] = 1/(y-x)
        if strip((p,),m,1):
            # Last-slot Pieri coefficient, telescoped on each row.
            val = 1.
            for j,q in enumerate(l,1):
                first = (p if j==1 else 0)+1-j
                last = q-j
                if first <= last:
                    val *= (x-first+1)/(x-last)
            weights[i] = sqrt(val/(p+1))
        for j,(l2,m2) in enumerate(path[:i]):
            if l2==l:
                swap[i,j] = swap[j,i] = sqrt(1-swap[i,i]**2)
            if m==m2:
                b_sym[i,j] = b_sym[j,i] = weights[i]*weights[j]
        b_sym[i,i] = weights[i]**2
    eye = np.eye(n)
    a_sym = (2*eye+np.diag(jm))/(p+1)-b_sym
    return eye-a_sym, eye-swap @ b_sym @ swap


def decoder(p,t):
    """One consistent real copy gauge. Columns are embedded hook pairs."""
    a,b = projectors(p,t)
    e = a @ b
    rank = round(np.trace(e))
    basis = []
    for _ in range(rank):
        v = e[:,np.argmax(np.diag(e))].copy()
        v /= np.linalg.norm(v)
        basis.append(v)
        e -= np.outer(v,v)
    return np.array(basis).T if rank else np.zeros((len(a),0))


def factorization(p, *, conjugate=True):
    """Return the two-sided decoded matrix and full pre-decoding leakage norm."""
    cells = list(tables(p))
    grouped = defaultdict(lambda:np.zeros(len(cells)))
    comb = defaultdict(dict)
    for j,table in enumerate(cells):
        for label,amp in _frame(table,True):
            grouped[label][j] += amp
        for (t,row,col),amp in _frame(table,False):
            if t not in comb:
                n = len(chains(p,t))
                comb[t] = np.zeros((n,n,len(cells)))
            paths = chains(p,t)
            comb[t][paths.index(row),paths.index(col),j] += amp
    ins = tuple(grouped)
    inp = np.stack(list(grouped.values()))
    rows, outs, err = [], [], 0.
    for t,frame in comb.items():
        before = frame @ inp.T
        d = decoder(p,t)
        out = np.einsum('ia,jb,ijk->abk',d,d,before)
        err += np.linalg.norm(before-np.einsum('ia,jb,abk->ijk',d,d,out))**2
        for x,y in product(range(d.shape[1]),repeat=2):
            outs.append((transpose(t) if conjugate else t,x,y))
            rows.append(out[x,y])
    mat = np.stack(rows)
    if conjugate:
        mat *= np.array([(-1)**(sum(xi)*sum(eta)) for _,xi,eta,_ in ins])
        ins = tuple(tuple(map(transpose,i)) for i in ins)
    return ins,tuple(outs),mat,sqrt(err)
