"""Small path model for a rectangle with arbitrary extra top boxes.

The coordinates are two rectangle factors followed by k distinguished
singletons. The first-mark rectangle exchange is in the positive edge
gauge. Only dense_skew() builds the independent [T/A] representation.
"""
from dataclasses import dataclass
from functools import lru_cache
from math import sqrt

import numpy as np


def _trim(parts):
    return tuple(x for x in parts if x)


def endpoints(p,r,t):
    """Upper and reflected lower shapes in the p by r diagram."""
    if len(t)>2*p:
        return None
    parts = t+(0,)*(2*p-len(t))
    upper = tuple(x-r for x in parts[:p])
    lower = tuple(r-x for x in reversed(parts[p:]))
    if lower[-1]<0 or any(x<y for x,y in zip(upper,lower,strict=True)):
        return None
    return _trim(upper),_trim(lower)


def _parents(p,r,t):
    for i,x in enumerate(t):
        if i+1<len(t) and t[i+1]==x:
            continue
        old = _trim(t[:i]+(x-1,)+t[i+1:])
        if endpoints(p,r,old) is not None:
            yield x-i-1,old


def _swap(paths,i):
    index = {w:j for j,w in enumerate(paths)}
    op = np.zeros((len(paths),len(paths)))
    for j,w in enumerate(paths):
        x,y = w[i:i+2]
        d = y-x
        op[j,j] = 1/d
        if abs(d)>1:
            op[index[w[:i]+(y,x)+w[i+2:]],j] = sqrt(1-1/d**2)
    return op


def _first(paths,p,r):
    index = {w:j for j,w in enumerate(paths)}
    op = np.zeros((len(paths),len(paths)))
    for j,w in enumerate(paths):
        d = w[0]-(r-p)
        op[j,j] = (p+r+d)/2
        if abs(d)<p+r:
            op[index[(r-p-d,)+w[1:]],j] = sqrt((p+r)**2-d**2)/2
    return op


def polar(matrix):
    u,_,vh = np.linalg.svd(matrix,full_matrices=False)
    return u @ vh


def positive_root(matrix):
    """Round integer spectra before taking roots to remove numerical nulls."""
    d,v = np.linalg.eigh(matrix)
    if np.max(abs(d-np.rint(d)))>1e-7:
        raise ArithmeticError("nonintegral JM spectrum")
    return (v*np.sqrt(np.maximum(0,np.rint(d)))) @ v.T


@dataclass(frozen=True)
class Model:
    paths: tuple
    top: tuple
    swaps: tuple
    first: np.ndarray
    last: np.ndarray
    source: np.ndarray
    local: np.ndarray
    frame: np.ndarray
    product: np.ndarray

    @property
    def generators(self):
        return tuple(self.frame.T @ s @ self.frame for s in self.swaps)

    def tableau_projector(self,contents):
        """Joint JM projection for a prescribed standard tableau of the marks."""
        result = np.eye(len(self.top))
        jm = np.zeros_like(result)
        for c,s in zip(contents[1:],self.generators,strict=True):
            jm = s @ jm @ s+s
            d,v = np.linalg.eigh(jm)
            block = v[:,abs(d-c)<1e-7]
            result = result @ block @ block.T
        return result


@lru_cache(maxsize=512)
def model(p,r,t):
    """Build the local-polar frame and the unnormalized all-top product."""
    if endpoints(p,r,t) is None:
        raise ValueError("no compatible rectangular total")
    k = sum(t)-2*p*r
    if k==0:
        one = np.eye(1)
        return Model(((),),((),),(),one,one,one,one,one,one)
    blocks = [(u,model(p,r,old)) for u,old in _parents(p,r,t)]
    paths = tuple(w+(u,) for u,child in blocks for w in child.paths)
    top = tuple(w+(u,) for u,child in blocks if u>r-p for w in child.top)
    swaps = tuple(_swap(paths,i) for i in range(k-1))
    first = _first(paths,p,r)
    last = first
    for s in swaps:
        last = s @ last @ s + s
    source = np.zeros((len(paths),len(top)))
    raw = np.zeros_like(source)
    factors = []
    i,j = 0,0
    for u,child in blocks:
        a,b = len(child.paths),len(child.top)
        if u>r-p:
            source[i:i+a,j:j+b] = child.frame
            raw[i:i+a,j:j+b] = child.product
            factors.extend([1/sqrt(2*p+u)]*b)
            j += b
        i += a
    root = positive_root(last)
    local = (root @ source)*factors
    product = (root @ raw)*factors
    return Model(paths,top,swaps,first,last,source,local,polar(local),product)


def dense_skew(p,r,t):
    """Independent H_1, H_k and legal projector in [T/A], up to line signs.

    Restrict the B positions to a fixed A tableau. For the legal projector
    move all marks next to A in a single permutation and select all paths
    staying within the first p rows of that factor.
    """
    if __package__:
        from . import square_recoupling as sr
    else:
        import square_recoupling as sr
    a = (r,)*p
    n = p*r
    k = sum(t)-2*n
    paths = model(p,r,t).paths
    basis = sr.words(a,t)
    index = {w:i for i,w in enumerate(basis)}
    embedded = np.zeros((len(basis),len(paths)))
    ancestors = []
    for j,w in enumerate(paths):
        nu = list(t)
        order = []
        for c in reversed(w):
            i = next(i for i,x in enumerate(nu) if x-1-i==c)
            order.append(i+1)
            nu[i] -= 1
        nu = _trim(nu)
        ancestors.append(nu)
        line, = sr.subduction(a,a,nu)
        for prefix,amp in zip(sr.words(a,nu),line[:,0],strict=True):
            embedded[index[prefix+tuple(reversed(order))],j] = amp
    ops = sr.generators(a,t)
    # Full JM minus the transposition sum with B on the skew suffix.
    jb = np.zeros((len(basis),len(basis)))
    for s in ops[:n]:
        jb = s @ jb @ s+s
    first = np.diag([p+w[0] for w in paths])-embedded.T @ jb @ embedded
    # The first n slots of the skew suffix belong to B.
    perm = tuple(range(n,n+k))+tuple(range(n))
    before = sr.action(a,t,perm).T @ embedded
    keep = np.array([max(w[:k])<=p for w in basis])
    legal = before[keep].T @ before[keep]
    # In the reordered suffix the last mark sees A and previous marks.
    eig = [p+(r if w[k-1]<=p else 0)+w[:k].count(w[k-1])-w[k-1]
           for w in basis]
    last = before.T @ (np.array(eig)[:,None]*before)
    return tuple(ancestors),first,last,legal


def copy_basis(projector,rank):
    """Select independent coordinate columns, then use their positive polar."""
    residual = projector.copy()
    pivots = []
    for _ in range(rank):
        i = int(np.argmax(np.diag(residual)))
        if residual[i,i] < .5/len(residual):
            raise ArithmeticError("unexpected rank loss")
        pivots.append(i)
        v = residual[:,i]/sqrt(residual[i,i])
        residual -= np.outer(v,v)
    return polar(projector[:,pivots])
