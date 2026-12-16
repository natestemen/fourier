"""Small dense checks of the real Hecke path and its signed-swap tangent.

Inputs use zero-based destination lists, ordered lexicographically. Hecke
generators satisfy T_i^2 = 1 + 2 sinh(t) T_i. No q-Fourier matrix is an input.
"""
from itertools import combinations, permutations
from math import cosh, exp, expm1, factorial, prod, sinh, sqrt, tanh

import numpy as np

if __package__:
    from .streaming_induction import (
        addable_rows, partitions, removable_rows, tableau_contents, tableaux,
    )
else:
    from streaming_induction import (
        addable_rows, partitions, removable_rows, tableau_contents, tableaux,
    )


def shapes(n):
    return tuple(tuple(x) for x in partitions(n))


def trace_weight(shape, t):
    """Generic degree divided by the q-factorial, q=exp(2t)."""
    shift = sum(i*a for i,a in enumerate(shape))
    hooks = [a-j + sum(x > j for x in shape[i+1:])
             for i,a in enumerate(shape) for j in range(a)]
    return exp(2*t*shift)/prod(expm1(2*t*h)/expm1(2*t) if t else h for h in hooks)


def branch_residues(shape, t):
    """Trace ratios from the addable/removable corner linear system."""
    add = [(shape+(0,))[i-1]+1-i for i in addable_rows(shape)]
    rem = [shape[i-1]-i for i in removable_rows(shape)]

    def site(u):
        return expm1(2*t*u)/(2*t) if t else u

    return {a: exp(-2*t*a)*prod(site(a)-site(b) for b in rem)
            /prod(site(a)-site(c) for c in add if c != a) for a in add}


def swap(g, a, b):
    return g[:a]+(g[b],)+g[a+1:b]+(g[a],)+g[b+1:]


def tangent(n):
    group = tuple(permutations(range(n)))
    index = {g:i for i,g in enumerate(group)}
    a = np.zeros((len(group),len(group)))
    for col,g in enumerate(group):
        for i,j in combinations(range(n),2):
            a[index[swap(g,i,j)],col] = -.5 if g[i] < g[j] else .5
    return a


def witness(n):
    return np.array([np.exp(1j*sum(i*x for i,x in enumerate(g))/n**2)
                     for g in permutations(range(n))])/sqrt(factorial(n))


def regular(n, i, t, left=False):
    """Return a generator and the corresponding undeformed ascent sign."""
    group = tuple(permutations(range(n)))
    index = {g:j for j,g in enumerate(group)}
    op = np.zeros((len(group),len(group)))
    d = np.zeros(len(group))
    for j,g in enumerate(group):
        if left:
            a,b = g.index(i),g.index(i+1)
            asc = a < b
            h = swap(g,min(a,b),max(a,b))
        else:
            asc = g[i] < g[i+1]
            h = swap(g,i,i+1)
        d[j] = 1 if asc else -1
        op[index[h],j] = 1.
        if not asc:
            op[j,j] = 2*sinh(t)
    return op,np.diag(d)


def young(shape, i, t):
    words = tableaux(shape)
    index = {w:j for j,w in enumerate(words)}
    u = np.zeros((len(words),len(words)))
    for j,w in enumerate(words):
        c = tableau_contents(w)
        axial = c[i+1]-c[i]
        z = sinh(t)/tanh(t*axial) if t else 1/axial
        u[j,j] = sinh(t)+z
        if abs(axial) > 1:
            u[index[swap(w,i,i+1)],j] = sqrt(cosh(t)**2-z*z)
    return u


def _reduced(g):
    """Record generators in the product order T_i1 ... T_il."""
    word = []
    while any(g[i] > g[i+1] for i in range(len(g)-1)):
        i = next(i for i in range(len(g)-1) if g[i] > g[i+1])
        word.append(i)
        g = swap(g,i,i+1)
    return word[::-1]


def fourier(n, t):
    words = tuple(_reduced(g) for g in permutations(range(n)))
    blocks = []
    for shape in shapes(n):
        matrices = [young(shape,i,t) for i in range(n-1)]
        columns = []
        for word in words:
            block = np.eye(len(tableaux(shape)))
            for i in word:
                block = block @ matrices[i]
            columns.append(block.ravel())
        blocks.append(sqrt(trace_weight(shape,t))*np.array(columns).T)
    return np.vstack(blocks)


def target(n, i, t, left=False):
    from scipy.linalg import block_diag

    blocks = []
    for shape in shapes(n):
        u = young(shape,i,t)
        eye = np.eye(len(u))
        blocks.append(np.kron(u,eye) if left else np.kron(eye,u))
    return block_diag(*blocks)


def young_in_group(n, i, t, left=False):
    """Compute the zero-parameter pullback directly in permutation coordinates."""
    group = tuple(permutations(range(n)))
    index = {g:j for j,g in enumerate(group)}
    jms = []
    for k in (i,i+1):
        op = np.zeros((len(group),len(group)))
        for j,g in enumerate(group):
            for h in range(k):
                a,b = sorted((g.index(h),g.index(k))) if left else (h,k)
                op[index[swap(g,a,b)],j] += 1
        jms.append(op)
    spec,basis = np.linalg.eigh(jms[1]-jms[0])
    spec = np.rint(spec)
    assert np.min(abs(spec)) >= 1
    x = spec*t

    def sinhc(z):
        out = np.ones_like(z)
        return np.divide(np.sinh(z),z,out=out,where=z!=0)

    g = np.sqrt(sinhc(x+t)*sinhc(x-t))
    den = cosh(t)*sinhc(x)
    k = g/den
    psi = (sinhc(np.array(t))*np.cosh(x)-g)/den/spec
    s,_ = regular(n,i,0.,left)
    return s @ ((basis*k) @ basis.T)+(basis*psi) @ basis.T


def anchored_defect(n, i, t, left=False, quadrature_order=12):
    """Independent double-commutator formula with Gauss quadrature for small n."""
    from scipy.linalg import expm

    a = tangent(n)
    s,d = regular(n,i,0.,left)
    h = a @ d-d @ a
    value = (1/cosh(t)-1)*s+(t/cosh(t)-tanh(t))*d
    nodes,weights = np.polynomial.legendre.leggauss(quadrature_order)
    for node,weight in zip(nodes,weights,strict=True):
        u = (1+node)/2
        v = expm(u*t*a)
        value += weight/2*(t*t*(1-u)/cosh(t)-t*tanh(t))*(v @ h @ v.T)
    return value


def _digit_word(g):
    """Adjacent letters of padded insertion cycles, -1 denotes an identity."""
    return tuple(h if h >= sum(x<g[j] for x in g[:j]) else -1
                 for j in range(len(g)-1,0,-1) for h in range(j))


class Twirl:
    """Direct enumerator of the affine intertwining operator (tiny n only)."""

    def __init__(self,n,t,anchored=False):
        self.dim = factorial(n)
        eye = np.eye(self.dim)
        group = tuple(permutations(range(n)))
        sides = []
        self.defects = {}
        for left in (True,False):
            ops = {}
            for i in range(n-1):
                s = regular(n,i,0.,left)[0]
                r = (regular(n,i,t,left)[0]-sinh(t)*eye)/cosh(t)
                b = young_in_group(n,i,t,left)
                ops[i] = s
                correction = anchored_defect(n,i,t,left) if anchored else r-s
                self.defects[left,i] = (b-s,correction,s)
            side = []
            for g in group:
                p = eye
                path = []
                for i in _digit_word(g):
                    if i >= 0:
                        path.append((left,i,p))
                        p = p @ ops[i]
                side.append((path,p))
            sides.append(side)
        self.paths = [(l+[(side,i,a @ p) for side,i,p in r],a @ b)
                      for l,a in sides[0] for r,b in sides[1]]

    def project(self,x):
        return sum(p @ x @ p.T for _,p in self.paths)/len(self.paths)

    def transfer(self,x):
        blocks = {key:(b @ x - x @ r) @ s for key,(b,r,s) in self.defects.items()}
        return sum(p @ blocks[side,i] @ p.T
                   for path,_ in self.paths for side,i,p in path)/len(self.paths)

    def series(self,degree):
        """Sum of trees with at most degree defect nodes."""
        coeff = [np.eye(self.dim)]
        for j in range(1,degree+1):
            block = self.transfer(coeff[-1])
            if j >= 2:
                block -= .5*self.project(sum(coeff[l].T @ coeff[j-l] for l in range(1,j)))
            coeff.append(block)
        return sum(coeff)
