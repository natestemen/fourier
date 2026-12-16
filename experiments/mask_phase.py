"""Small checks for Fourier-side parity of an alternating submatrix.

The integer bit at position i represents point i+1. The group convention
is a zero-based destination tuple. Full matrices here are for checks only.
"""
from functools import lru_cache
from itertools import permutations
from math import factorial, sqrt

import numpy as np

if __package__:
    from .seed_both import reference
    from .streaming_induction import fourier_basis, shape_of_word, tableaux, young_generator
else:
    from seed_both import reference
    from streaming_induction import fourier_basis, shape_of_word, tableaux, young_generator


def alternating(n):
    return sum(1 << i for i in range(1,n,2))


def image(g, x):
    return sum(1 << j for i,j in enumerate(g) if (x >> i) & 1)


def sign(g, a, b):
    return (-1)**((a & image(g,b)).bit_count())


def layers(n, mask):
    """Return two disjoint-swap layers and the complement bit."""
    if n < 2 or n%4 == 0 or not 0 <= mask < 2**n:
        raise ValueError("need N >= 2, N not a multiple of 4, and a legal mask")
    if n%2:
        flip = (mask.bit_count() ^ (n//2)) & 1
        base = ()
    else:
        flip = 0
        base = () if mask.bit_count()%2 else None
    delta = mask ^ (flip*((1 << n)-1)) ^ (alternating(n) if base is not None else 0)
    swaps = [[],[]]
    bit = 0
    for i in range(n-1):
        bit ^= (delta>>i) & 1
        if bit:
            swaps[i%2].append(i)
    assert bit == delta>>(n-1)
    return (base,tuple(swaps[0]),tuple(swaps[1])),flip


def permutation(n, edges):
    g = list(range(n))
    for i in edges:
        g[i],g[i+1] = g[i+1],g[i]
    return tuple(g)


def split_phase(n, a, b):
    left,u = layers(n,a)
    right,v = layers(n,b)
    correction = (-1)**(u*b.bit_count()+v*a.bit_count()+u*v)
    return correction,left,right


def nine_sign(g, a, b):
    n = len(g)
    e = alternating(n)
    phase,left,right = split_phase(n,a,b)
    for l in left:
        if l is None:
            continue
        x = image(permutation(n,l),e)
        for r in right:
            if r is None:
                continue
            y = image(permutation(n,r),e)
            phase *= sign(g,x,y)
    return phase


@lru_cache(maxsize=64)
def _young_layer(n, edges, right):
    from scipy.linalg import block_diag
    from fourier.diagrams import partitions

    blocks = []
    for part in partitions(n):
        shape = tuple(part)
        eye = np.eye(len(tableaux(shape)))
        u = eye
        for i in edges:
            u = young_generator(shape,i+1) @ u
        blocks.append(np.kron(eye,u) if right else np.kron(u,eye))
    return block_diag(*blocks)


@lru_cache(maxsize=8)
def fixed_matrix(n):
    e = alternating(n)
    f = reference(n)
    return (f * [sign(g,e,e) for g in permutations(range(n))]) @ f.T.conj()


def synthesized_matrix(n,a,b):
    phase,left,right = split_phase(n,a,b)
    out = phase*np.eye(factorial(n))
    d = fixed_matrix(n)
    for l in left:
        for r in right:
            if l is None or r is None:
                continue
            h = _young_layer(n,l,False) @ _young_layer(n,r,True)
            out = h @ d @ h.T @ out
    return out


def walsh(n):
    out = np.ones((1,1))
    for _ in range(n):
        out = np.kron(out,[[1.,1.],[1.,-1.]])
    return out/sqrt(2**n)


def bv_masks(g, exact_oracle=False):
    """Columns give both complete Bernstein–Vazirani maps on the mask."""
    n = len(g)
    oracle = sign if exact_oracle else nine_sign
    characters = np.array([[oracle(g,a,b) for a in range(2**n)]
                            for b in range(2**n)])/sqrt(2**n)
    h = walsh(n)
    return h @ characters,h @ characters.T


def one_sided(n, size):
    """Assemble the common hidden-permutation state, expose the Young prefix."""
    if n > size:
        raise ValueError("short carrier")
    labels = fourier_basis(size)
    group = tuple(permutations(range(size)))
    f = reference(size)
    inputs = tuple(h+tuple(range(n,size)) for h in permutations(range(n)))
    lookup = {g:i for i,g in enumerate(group)}
    inv = [tuple(np.argsort(g)) for g in group]
    # The bit slice update stores g^{-1} h, including every padding point.
    ids = np.array([[lookup[tuple(g[x] for x in h)] for h in inputs] for g in inv])
    cols = np.arange(len(inputs))
    blocks = {}
    for i,(shape,p,q) in enumerate(labels):
        sub = shape_of_word(p[:n])
        key = (shape,p[n:],q)
        by_copy = blocks.setdefault(sub,{})
        arr = by_copy.setdefault(key,np.zeros((len(tableaux(sub)),len(group),len(inputs)),
                                               dtype=complex))
        row = tableaux(sub).index(p[:n])
        arr[row,ids,cols] = f[i,:,None]/sqrt(len(group))
    return {s:np.concatenate(tuple(a.values()),axis=1) for s,a in blocks.items()}


def shuffle_sign(g, a):
    """Sign of the order of preimages restricted to output colours."""
    inverse = tuple(np.argsort(g))
    return (-1)**sum(inverse[i]>inverse[j] for i in range(len(g))
                     for j in range(i+1,len(g)) if (a>>i)&(a>>j)&1)


def mask_spectrum(n):
    """Return the squared shape amplitudes of D applied to the trivial label."""
    e = alternating(n)
    column = np.array([sign(g,e,e) for g in permutations(range(n))])/sqrt(factorial(n))
    out = {}
    for (lam,_,_),value in zip(fourier_basis(n),reference(n) @ column,strict=True):
        out[lam] = out.get(lam,0.) + abs(value)**2
    return out


def potential(lam, n):
    return max(0,(lam[0] if lam else 0)-(n-n//4))


def query_drift(m,n):
    """Compute the norms for (A W - W A_m) and [A, I - 2 W W*]."""
    if __package__:
        from .fourier_extension import extension
    else:
        from fourier_extension import extension

    w = extension(m,n)
    a = np.array([potential(lam,n) for lam,_,_ in fourier_basis(n)])
    start = np.array([potential(lam,n) for lam,_,_ in fourier_basis(m)]) if m else np.zeros(1)
    residual = (a[:,None]-start[None,:])*w
    projector = w @ w.T
    commutator = -2*(a[:,None]-a[None,:])*projector
    return np.linalg.norm(residual,2),np.linalg.norm(commutator,2)


def mixed_character_checks(n):
    """Dense output trace against each left action and character prediction."""
    from math import comb

    group = tuple(permutations(range(n)))
    positions = {g:i for i,g in enumerate(group)}
    f = reference(n)
    signs = np.array([sign(g,alternating(n),alternating(n)) for g in group])
    rows,diag = {},{}
    for i,(s,p,q) in enumerate(fourier_basis(n)):
        rows.setdefault(s,[]).append(i)
        if p==q:
            diag.setdefault(s,[]).append(i)
    k = n//2
    for pi in group:
        order = [positions[tuple(pi[j] for j in g)] for g in group]
        u = (alternating(n) ^ image(pi,alternating(n))).bit_count()
        moment = (-1)**(u//2)*comb(k,u//2)/comb(n,u)
        for s,idx in rows.items():
            coeff = f[idx] * signs
            observed = np.vdot(coeff[:,order],coeff)/len(idx)
            trace = f[diag[s],positions[pi]].sum()/f[diag[s],0].sum()
            yield observed,trace*moment
