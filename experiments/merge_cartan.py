"""Small checks of Cartan loading, prefix pair ranks and determinant anchors."""
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, permutations, product
from math import comb, factorial, prod, sqrt

import numpy as np

from .streaming_induction import tableaux, shape_of_word, tableau_contents


def complement(rect, shape):
    """The 180-degree complement, as a straight shape."""
    return tuple(x for x in reversed([w-(shape[i] if i < len(shape) else 0)
                                      for i,w in enumerate(rect)]) if x)


def transpose(shape, width=None):
    return tuple(sum(w > j for w in shape)
                 for j in range(width if width is not None else max(shape, default=0)))


def unitary_dim(d, shape):
    if len(shape) > d:
        return 0
    x = tuple(shape)+(0,)*(d-len(shape))
    return prod(x[i]-x[j]+j-i for i,j in combinations(range(d), 2)) // prod(
        factorial(i) for i in range(d))


def specht_dim(shape):
    return factorial(sum(shape)) // prod(
        w-j+sum(a > j for a in shape[i+1:])
        for i,w in enumerate(shape) for j in range(w))


def box_shapes(d, w):
    if d == 0:
        yield ()
    else:
        yield ()
        for i in range(1, w+1):
            for suffix in box_shapes(d-1, i):
                yield (i,)+suffix


def mask_ratio(a,b):
    gamma = tuple(x+y for x,y in zip(a,b,strict=True))
    return Fraction(specht_dim(gamma),
                    specht_dim(a)*specht_dim(b)*comb(sum(gamma), sum(a)))


def prefix_weight(d, w, t, kappa, eta):
    """Marginal at t for two w-by-d children, summing over total shape."""
    n = d*w
    return Fraction(prod(unitary_dim(d, z)*unitary_dim(w, transpose(z))
                         for z in (kappa, eta)), comb(2*n,t))


@lru_cache(maxsize=None)
def _corner_columns(d,w):
    """Embedding [a] x [a] into [a+a] by complementary tableau words."""
    a, gamma = (w,)*d, (2*w,)*d
    loc = {p:i for i,p in enumerate(tableaux(gamma))}
    child = tableaux(a)
    out = np.zeros((len(loc), len(child)**2))
    for j,(p,q) in enumerate(product(child,repeat=2)):
        full = p+tuple(d+1-i for i in q[::-1])
        out[loc[full],j] = 1
    return out


def _permute(shape, matrix, dest):
    """Left multiply a thin matrix by the Young representative of dest."""
    words = tableaux(shape)
    lookup = {w:i for i,w in enumerate(words)}
    contents = np.array([tableau_contents(w) for w in words])
    order = list(range(len(dest)))
    for i, j in enumerate(np.argsort(dest)):
        k = order.index(j)
        while k > i:
            order[k-1],order[k] = order[k],order[k-1]
            diag = 1./(contents[:,k]-contents[:,k-1])
            src = [lookup.get(w[:k-1]+(w[k], w[k-1])+w[k+1:],0) for w in words]
            matrix = diag[:,None]*matrix+np.sqrt(1-diag**2)[:,None]*matrix[src]
            k -= 1
    return matrix


@lru_cache(maxsize=None)
def restricted_matrix(d,w,t,u):
    """Adjoint evaluation at the canonical u-mask, divided by sqrt(mask_ratio)."""
    n = d*w
    v = t-u
    mask = list(range(u))+list(range(t,t+n-u))
    dest = mask+list(range(u,t))+list(range(t+n-u,2*n))
    dest[n:] = dest[n:][::-1]
    assert v >= 0 and sorted(dest) == list(range(2*n))
    return _permute((2*w,)*d, _corner_columns(d,w), dest)


def schmidt_values(d,w,kappa,eta,lam):
    """Singular values across prefix and suffix, one fixed mask and three shapes."""
    a = (w,)*d
    gamma = (2*w,)*d
    u, v, t = sum(kappa), sum(eta), sum(lam)
    assert u+v == t
    rows = [i for i,p in enumerate(tableaux(gamma)) if shape_of_word(p[:t]) == lam]
    cols = [i for i,(p,q) in enumerate(product(tableaux(a),repeat=2))
            if shape_of_word(p[:u]) == kappa and shape_of_word(q[:v]) == eta]
    mat = restricted_matrix(d,w,t,u)[np.ix_(rows,cols)]
    dims = [specht_dim(s) for s in (lam,complement(gamma,lam),kappa,
                                     complement(a,kappa),eta,complement(a,eta))]
    # Tableau enumeration is by removable boxes, so consecutive prefix
    # coordinates run faster than the suffix coordinates.
    x,y,j,k,l,h = dims
    realigned = mat.reshape(y,x,k,j,h,l).transpose(1,3,5,0,2,4).reshape(x*j*l,-1)
    return np.linalg.svd(realigned,compute_uv=False)


def alternating(columns):
    """Normalized alternating word expansion of a tuple of sorted subsets."""
    norm = sqrt(prod(factorial(len(c)) for c in columns))
    for terms in product(*(permutations(t) for t in columns)):
        inv = sum(a > b for z in terms for a,b in combinations(z,2))
        yield sum(terms,()), (-1)**inv/norm


def _lowering_basis(d, lengths):
    """Real basis for V_lambda in a product of exterior powers by matrix units."""
    states = list(product(*(combinations(range(d), n) for n in lengths)))
    loc = {s:i for i,s in enumerate(states)}
    lowering = []
    for i in range(d-1):
        op = np.zeros((len(states),)*2)
        for j,s in enumerate(states):
            for k,c in enumerate(s):
                if i in c and i+1 not in c:
                    new = tuple(i+1 if t == i else t for t in c)
                    op[loc[s[:k]+(new,)+s[k+1:]],j] = 1.
        lowering.append(op)
    basis = [np.eye(len(states))[0]]
    for x in basis:
        for op in lowering:
            v = op@x
            for b in basis:
                v -= b*(v@b)
            if np.linalg.norm(v) > 1.e-10:
                basis.append(v/np.linalg.norm(v))
    return states, np.array(basis)


def hodge_anchor(d, w, shape):
    """Expand the physical U(d) Bell state and complement its right columns."""
    lengths = transpose(shape,w)
    states, basis = _lowering_basis(d,lengths)
    assert len(basis) == unitary_dim(d,shape)
    coeffs = basis.T @ basis/sqrt(len(basis))
    state = {}
    for i,j in zip(*np.nonzero(abs(coeffs) > 1.e-13),strict=True):
        right = tuple(tuple(x for x in range(d) if x not in c) for c in states[j])
        inv = sum(x-k for c in states[j] for k,x in enumerate(c))
        for word,amp in alternating(states[i]+right):
            state[word] = coeffs[i,j]*(-1)**inv*amp
    return state


def young_anchor(d,w,shape):
    """Independent adjacent-swap propagation from the full column-reading line."""
    lens = transpose(shape,w)
    order = [(j,i) for j in range(w) for i in range(d)]
    target = [(j,i) for j,i in order if i < lens[j]]+[
        (j,i) for j,i in order if i >= lens[j]]
    state = dict(alternating((tuple(range(d)),)*w))
    for i,box in enumerate(target):
        k = order.index(box)
        while k > i:
            a,b = order[k-1:k+1]
            diag = 1./(b[0]-b[1]-a[0]+a[1])
            assert abs(diag) < 1
            new = {}
            for word,amp in state.items():
                swapped = word[:k-1]+(word[k],word[k-1])+word[k+1:]
                new[swapped] = new.get(swapped,0.)+amp
                new[word] = new.get(word,0.)-diag*amp
            state = {s:x/sqrt(1-diag**2) for s,x in new.items() if abs(x)>1.e-14}
            order[k-1],order[k] = order[k],order[k-1]
            k -= 1
    return state


def opposite_hooks(height, width):
    """A rectangular tableau difficult for recursive bounding-box padding."""
    prefix = [(0, 0)]
    for j in range(1, max(height, width)-1):
        if j < height-1:
            prefix.append((j, 0))
        if j < width-1:
            prefix.append((0, j))
    suffix = [(height-1-i, width-1-j) for i,j in reversed(prefix)]
    occupied = set(prefix+suffix)
    middle = [z for z in product(range(height),range(width)) if z not in occupied]
    return tuple(prefix+middle+suffix)
