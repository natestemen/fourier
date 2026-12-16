"""Dense checks for the regular Clifford module and a packet lower bound.

The test uses explicit Fourier columns only as independent references.
The three-selector transfer and the point leaf themselves use no full QFT.
"""
from functools import lru_cache
from itertools import permutations
from math import comb, factorial, sqrt

import numpy as np

from point_hook import peel
from seed_both import reference
from spin_phase import blade, gamma, spin_bell, spin_lifts
from streaming_induction import fourier_basis, tableaux, young_generator


def arm_span(shape):
    return shape[0]+len(shape)-1


def intersection(shape, leg):
    return min(shape[0],sum(shape)-leg)+min(len(shape)-1,leg)


@lru_cache(maxsize=None)
def regular_leaf(n, j):
    """Apply the computed preimage to the body Majorana and unpeel."""
    labels = fourier_basis(n)
    pos = {v:i for i,v in enumerate(labels)}
    swap = [pos[s,q,p] for s,p,q in labels]
    cut = peel(n,j)[:,swap].reshape(n, factorial(n-1), factorial(n))
    return np.einsum("jpq,jpr,jab->qarb",cut,cut,gamma(n),
                     optimize=True).reshape((factorial(n)*2**(n//2),)*2)


def signed_preimage(g):
    """Exterior action of the inverse point permutation, all grades."""
    n = len(g)
    inv = tuple(np.argsort(g))
    mat = np.zeros((1<<n,1<<n))
    for s in range(1<<n):
        raw = [inv[j] for j in range(n) if s>>j&1]
        inversions = sum(x>y for j,x in enumerate(raw) for y in raw[j+1:])
        mat[sum(1<<x for x in raw),s] = (-1)**inversions
    return mat


def transfer(g):
    """One selected product writes a Bell blade, two more erase its address."""
    n = len(g)
    d = 1 << (n//2)
    ops = gamma(n)[np.argsort(g)]
    blades = np.stack([blade(ops,s) for s in range(1<<n)])
    states = blades/sqrt(d)
    # For each output vector run the joint conjugation Walsh sandwich.
    # Compress the probe dimension to a character only after checking that
    # the other matrix coefficients are exactly zero.
    flags = np.zeros((1<<n,1<<n),dtype=complex)
    for q,u in enumerate(blades):
        after = (u @ states) @ u.conj().T
        phase = np.einsum("iab,iab->i",states.conj(),after)
        assert np.linalg.norm(after-phase[:,None,None]*states) < 1e-12
        flags[q,:] = phase
    h = np.array([[(-1)**((q&z).bit_count()) for z in range(1<<n)]
                  for q in range(1<<n)])
    decode = [s^(((1<<n)-1)*(s.bit_count()&1)) for s in range(1<<n)]
    residual = h @ flags/(1<<n)
    assert np.linalg.norm(residual[decode,:]-np.eye(1<<n)) < 1e-12
    return states.reshape(1<<n,-1).T


@lru_cache(maxsize=None)
def channels(n):
    group = tuple(permutations(range(n)))
    bell = spin_bell(n)
    return np.stack([transfer(g) for g in group]) @ bell.conj().T


def mixed_regular(shape):
    """Rows in hidden permutation basis, followed by body and work spins."""
    n = sum(shape)
    d = 1 << (n//2)
    fixed = tableaux(shape)[0]
    ids = [j for j,(s,p,q) in enumerate(fourier_basis(n)) if s==shape and q==fixed]
    coeff = reference(n)[ids].T
    # A blank first spin in the simultaneous inverse spin action.
    return np.einsum("hp,habw->habpw",coeff,channels(n)[:,:,:d].reshape(-1,d,d,d))


def full_regular(shape):
    """The direct one-sided extractor on the full exterior input."""
    n = sum(shape)
    fixed = tableaux(shape)[0]
    ids = [j for j,(s,p,q) in enumerate(fourier_basis(n)) if s==shape and q==fixed]
    f = reference(n)
    return np.einsum("ah,hp,hij->aipj",f,f[ids].T,channels(n) @ spin_bell(n),
                     optimize=True)


def translated_projective(shape, j):
    """Apply S_A(s_j)^dagger R(s_j) to the embedded data."""
    n = sum(shape)
    group = tuple(permutations(range(n)))
    pos = {g:i for i,g in enumerate(group)}
    data = mixed_regular(shape)
    output = np.zeros_like(data)
    for i,g in enumerate(group):
        dest = tuple(j+1 if z==j else j if z==j+1 else z for z in g)
        spin = spin_lifts(gamma(n)[np.argsort(dest)])[j]
        output[pos[dest]] = np.einsum("xa,abpw->xbpw",spin.conj().T,data[i])
    return output


def random_walk(n, t):
    """Integer number of t-step hypercube walks to each parity word."""
    walks = [1]+[0]*((1<<n)-1)
    for _ in range(t):
        walks = [sum(walks[x^(1<<j)] for j in range(n)) for x in range(1<<n)]
    return walks


def walk_bound(n, t):
    """Unnormalized Fourier absolute-value bound for max endpoint counts."""
    return sum(comb(n,j)*abs(n-2*j)**t for j in range(n+1))


def paired_columns(n):
    """One endpoint per adjacent pair, with the high bit exactly E."""
    assert n%2 == 0
    width = (n-1).bit_length()
    codes = [z for i in range(n//2) for z in (i,(1<<width)-1-i)]
    return tuple(tuple((x >> j)&1 for x in codes) for j in range(width))


def decode_clifford(g):
    """Use one fixed mask on a fresh Bell state per column and remove signs."""
    n = len(g)
    columns = paired_columns(n)
    lookup = {tuple(x):i for i,x in enumerate(zip(*columns,strict=True))}
    words = []
    amplitude = 1.
    for col in columns:
        raw = np.argsort(g)
        # Match the alternating mask to this column, keeping pair order.
        mapped = [i if col[i] else i+1 for i in range(0,n,2)]
        ops = gamma(n)[raw[mapped]]
        spin = blade(ops,(1<<len(ops))-1)
        state = spin_bell(n).conj().T @ spin.reshape(-1)/sqrt(len(spin))
        index = int(np.argmax(abs(state)))
        words.append([(index>>i)&1 for i in range(n)])
        amplitude *= state[index]
    recovered = [lookup[tuple(x)] for x in zip(*words,strict=True)]
    for col in columns:
        values = [recovered.index(i) for i,x in enumerate(col) if x]
        amplitude *= (-1)**sum(x>y for j,x in enumerate(values) for y in values[j+1:])
    return tuple(recovered), amplitude


def even_split(mask):
    """Construct an even mask as two matching-layer translates of E."""
    n = len(mask)
    assert sum(mask)%2 == 0 and n%2 == 0
    table = [list(range(n)),list(range(n))]
    parity = 0
    for j,x in enumerate(mask[:-1]):
        parity ^= x
        if parity:
            row = table[j%2]
            row[j],row[j+1] = row[j+1],row[j]
    return tuple(tuple(z%2 for z in row) for row in table)


def relative_decode(g):
    """Walsh results relative to slot zero, with two translated anchor masks."""
    n = len(g)
    assert n>=6 and n%2 == 0
    columns = paired_columns(n)
    lookup = {tuple(x):i for i,x in enumerate(zip(*columns,strict=True))}

    def relative(col):
        return tuple(col[g[i]]^col[g[0]] for i in range(n))

    words = list(map(relative,columns))
    base = columns[-1]
    anchors = []
    for i in (0,1):
        shifted = list(base)
        shifted[i],shifted[i+1] = shifted[i+1],shifted[i]
        pair = tuple(x^y for x,y in zip(words[-1],relative(shifted),strict=True))
        anchors.append({j for j,x in enumerate(pair) if x == (sum(pair)==2)})
    hit, = anchors[0] & anchors[1]
    adjusted = [[x^word[hit]^col[1] for x in word]
                for word,col in zip(words,columns,strict=True)]
    return tuple(lookup[tuple(x)] for x in zip(*adjusted,strict=True))
