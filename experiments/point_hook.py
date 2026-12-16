"""One-point coset split and exterior couplings from time-cut induction.

Dense checks only. All computational point labels here are zero-based.
The induction routine internally uses one-based transversals.
"""
from collections import defaultdict
from functools import lru_cache
from itertools import combinations, permutations
from math import factorial, sqrt

import numpy as np

from induction_swaps import induction_swaps
from streaming_induction import (
    added_row, fourier_basis, induction_bases, partitions, shape_of_word, tableaux,
    young_transversal,
)


@lru_cache(maxsize=None)
def insertion(old):
    u, residual = induction_swaps(old)
    assert np.linalg.norm(residual) < 1e-12
    incoming, outgoing = induction_bases(old)
    return u, incoming, outgoing


@lru_cache(maxsize=None)
def peel(n, j):
    """Row (i,old P,old Q); column (new shape,new P,new Q)."""
    assert 0 <= j < n
    old_basis = fourier_basis(n-1)
    new_basis = fourier_basis(n)
    col = {v: i for i, v in enumerate(new_basis)}
    row = {v: i for i, v in enumerate(old_basis)}
    out = np.zeros((len(new_basis), len(new_basis)))
    for part in partitions(n-1):
        old = tuple(part)
        u, incoming, outgoing = insertion(old)
        for q in tableaux(old):
            rows = [(i-1)*len(old_basis)+row[old,p,q] for i,p in incoming]
            cols = [col[x.endpoint,x.word,q+(added_row(old,x.endpoint),)]
                    for x in outgoing]
            out[np.ix_(rows, cols)] = u.T
    # Send the argument j to the last slot by right multiplication by t_j.
    # Fourier coefficients therefore transform by rho(t_j)^T on Q.
    for part in partitions(n):
        shape = tuple(part)
        right = young_transversal(shape, n, j+1).T
        for p in tableaux(shape):
            ids = [col[shape,p,q] for q in tableaux(shape)]
            out[:,ids] = out[:,ids] @ right
    return out


@lru_cache(maxsize=None)
def point_frame(shape):
    """Frobenius reciprocity on one carrier, returning all branching copies.

    Each entry has axes (new Young index, old restriction copy, old
    Young index, point). No Fourier transform is used.
    """
    n = sum(shape)
    words = tableaux(shape)
    prefixes = {shape_of_word(w[:-1]) for w in words}
    frames = defaultdict(list)
    for old in sorted(prefixes):
        u, incoming, outgoing = insertion(old)
        lifted = np.zeros((len(incoming), len(words), n))
        for r, (i, p) in enumerate(incoming):
            source = next(a for a,w in enumerate(words) if w[:-1] == p)
            lifted[r,:,i-1] = young_transversal(shape,n,i).T[source]
        data = np.einsum("ab,bpi->api", u, lifted)
        for new in {x.endpoint for x in outgoing}:
            frames[new].append(data[[x.endpoint == new for x in outgoing]])
    return {s: np.stack(v, axis=1) for s,v in frames.items()}


def exterior_frame(shape, degree):
    """Antisymmetrize point labels, then couple one point at a time."""
    n = sum(shape)
    assert 0 <= degree <= n
    sets = tuple(combinations(range(n),degree))
    signed = np.zeros((n,)*degree+(len(sets),))
    for i, subset in enumerate(sets):
        for order in permutations(subset):
            inv = sum(x > y for j,x in enumerate(order) for y in order[j+1:])
            signed[order+(i,)] = (-1)**inv/sqrt(factorial(degree))
    d = len(tableaux(shape))
    # Leading axes are current Young index, spectators, and original index.
    initial = np.tensordot(np.eye(d), signed, axes=0)
    blocks = {shape: initial[:,None]}
    for _ in range(degree):
        nxt = defaultdict(list)
        for old, data in blocks.items():
            for new, frame in point_frame(old).items():
                result = np.einsum("ubpi,paci...->ubac...",frame,data)
                nxt[new].append(result.reshape(len(frame),-1,*result.shape[3:]))
        blocks = {s: np.concatenate(v,axis=1) for s,v in nxt.items()}
    return blocks


def hook_pair_multiplicity(n, r, s, j):
    """Two-row multiplicity by restriction to both sides of a cut."""
    def shared(cut):
        if cut == 0:
            return int(r == s)
        return sum(a+b <= min(r,s) and max(r,s) <= a+b+1
                   for a in range(cut) for b in range(n-cut))
    return shared(j)-(shared(j-1) if j else 0)


def hook_pair_formula(n, r, s, j):
    """Closed two-row multiplicity for the product of two ordinary hooks."""
    if j == 0:
        return int(r == s)
    if j == 1:
        return int(abs(r-s) <= 1 and not (r == s and r in (0,n-1)))
    return sum(r-a in (0,1) and s-a in (0,1) for a in range(j-1,n-j))


def alternating_spectrum(n):
    """Signed intersection eigenvalues and exact probability by two-row type."""
    from fractions import Fraction
    from math import comb
    k = n//2
    for j in range(k+1):
        m = k-j
        coeff = 0 if n%2 == 0 and m%2 else (-1)**(m//2)*comb(m,m//2)
        eigen = (-2)**j*coeff
        mult = comb(n,j)-(comb(n,j-1) if j else 0)
        yield eigen, Fraction(mult*eigen**2,comb(n,k)**2)


def reachable_limit(n, caps):
    """Largest reachable two-row index from the trivial shape, N >= 4."""
    arms = sorted((a for a in caps if a), reverse=True)
    assert n >= 4 and all(1 <= a <= (n-1)//2 for a in arms)
    return min(n//2, 1+sum(arms[1:]), (sum(arms)+len(arms))//2)
