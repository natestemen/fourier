"""Dense reference for Young-subgroup Fourier extension.

The local branching probabilities use independent combinatorial LR
counts. The skew matrix units use explicit small symmetric groups.
No gate-count conclusion follows from this enumerative model.
"""
from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import permutations, product
from math import factorial, sqrt

import numpy as np

if __package__:
    from .seed_both import reference
    from .streaming_induction import fourier_basis, tableaux
    from .strip_lift import extensions, orbit, representation
else:
    from seed_both import reference
    from streaming_induction import fourier_basis, tableaux
    from strip_lift import extensions, orbit, representation


@lru_cache(maxsize=None)
def lr_count(mu,alpha,nu):
    """Count ballot semistandard fillings of nu/mu of weight alpha."""
    if (sum(nu)!=sum(mu)+sum(alpha) or len(mu)>len(nu)
            or any(w>v for w,v in zip(mu,nu))):
        return 0
    start = mu+(0,)*(len(nu)-len(mu))
    cells = [(i,j) for i,w in enumerate(nu) for j in range(w-1,start[i]-1,-1)]
    counts = [0]*len(alpha)
    filling = {}

    def visit(k):
        if k==len(cells):
            return 1
        i,j = cells[k]
        total = 0
        # Read top to bottom, right to left. Both neighbors are known.
        for a in range(filling.get((i-1,j),-1)+1,filling.get((i,j+1),len(alpha)-1)+1):
            if counts[a]==alpha[a] or (a and counts[a]==counts[a-1]):
                continue
            filling[i,j] = a
            counts[a] += 1
            total += visit(k+1)
            counts[a] -= 1
            del filling[i,j]
        return total

    return visit(0)


@lru_cache(maxsize=None)
def matrix_units(mu,alpha,nu):
    """Return all raw matrix units with indices (P,Q,skew-left,skew-right)."""
    b = sum(alpha)
    words,skew = orbit(mu,b,nu)
    ref = np.array([representation(alpha,g) for g in permutations(range(1,b+1))])
    units = len(tableaux(alpha))/factorial(b)*np.einsum(
        'gab,gij->abij',ref,skew,optimize=True)
    return words,units


@lru_cache(maxsize=None)
def transitions(mu,alpha):
    """Destination, exact probability, LR rank, skew words and normalized units."""
    m,b = sum(mu),sum(alpha)
    result = []
    for nu in sorted({end for end,_ in extensions(mu,b)}):
        copies = lr_count(mu,alpha,nu)
        if not copies:
            continue
        prob = F(len(tableaux(nu))*factorial(m)*factorial(b)*copies,
                 len(tableaux(mu))*factorial(m+b)*len(tableaux(alpha)))
        words,units = matrix_units(mu,alpha,nu)
        result.append((nu,prob,copies,words,units/sqrt(copies)))
    return tuple(result)


@lru_cache(maxsize=None)
def block_column(mu,alpha,left,right):
    basis = tableaux(alpha)
    i,j = basis.index(left),basis.index(right)
    result = []
    for nu,prob,_,words,units in transitions(mu,alpha):
        for a,b in zip(*np.nonzero(units[i,j]),strict=True):
            result.append((nu,words[a],words[b],sqrt(prob)*units[i,j,a,b]))
    return tuple(result)


def extension(blocks):
    """Map product Fourier labels into full Young coordinates without F_n."""
    rows = {label:i for i,label in enumerate(fourier_basis(sum(blocks)))}
    result = np.zeros((len(rows),np.prod([factorial(b) for b in blocks])))
    for column,labels in enumerate(product(*(fourier_basis(b) for b in blocks))):
        state = {((),(),()):1.}
        for label in labels:
            nxt = defaultdict(float)
            for (mu,p,q),amplitude in state.items():
                for nu,x,y,v in block_column(mu,*label):
                    nxt[nu,p+x,q+y] += v*amplitude
            state = nxt
        for label,amplitude in state.items():
            result[rows[label],column] = amplitude
    return result


@lru_cache(maxsize=None)
def dense(n):
    return reference(n).real


def subgroup_fourier(blocks):
    result = np.ones((1,1))
    for b in blocks:
        result = np.kron(result,dense(b))
    return result


def restricted_columns(blocks):
    """Direct F_n columns on actual block permutations, in product order."""
    n = sum(blocks)
    full = {g:i for i,g in enumerate(permutations(range(1,n+1)))}
    factors = []
    offset = 0
    for b in blocks:
        factors.append(tuple(permutations(range(offset+1,offset+b+1))))
        offset += b
    cols = [full[sum(g,())] for g in product(*factors)]
    return dense(n)[:,cols]
