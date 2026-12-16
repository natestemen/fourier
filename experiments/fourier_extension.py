"""Small Fourier-side prefix embeddings, with no spectral decomposition."""
from functools import lru_cache
from itertools import permutations
from math import factorial, sqrt

import numpy as np

if __package__:
    from .plancherel_path import dim
    from .streaming_induction import fourier_basis, shape_of_word
else:
    from plancherel_path import dim
    from streaming_induction import fourier_basis, shape_of_word


@lru_cache(maxsize=None)
def extension(m,n):
    """Each row has at most one nonzero entry, recovered from its two prefixes."""
    if not 0 <= m <= n:
        raise ValueError("invalid prefix")
    small = fourier_basis(m) if m else (((),(),()),)
    col = {x:i for i,x in enumerate(small)}
    out = np.zeros((factorial(n),factorial(m)))
    for i,(lam,p,q) in enumerate(fourier_basis(n)):
        if p[m:]!=q[m:]:
            continue
        mu = shape_of_word(p[:m])
        out[i,col[mu,p[:m],q[:m]]] = sqrt(factorial(m)*dim(lam)/(factorial(n)*dim(mu)))
    return out


def subgroup_rows(m,n):
    lookup = {g:i for i,g in enumerate(permutations(range(n)))}
    return [lookup[g+tuple(range(m,n))] for g in permutations(range(m))]


def matching_input(bits):
    return tuple(2*i+(u^bit) for i,bit in enumerate(bits) for u in range(2))


def query_boundary(bits,chosen,expected):
    """Edges across a partial assignment predicate among hidden matching inputs."""
    group = [matching_input(s) for s in bits]
    pred = np.array([all(g[i]==v for i,v in zip(chosen,expected,strict=True)) for g in group])
    labels = np.array(bits)
    edge = (labels[:,None]!=labels[None,:]).sum(axis=2)==1
    return (edge & (pred[:,None]!=pred[None,:])).astype(float)
