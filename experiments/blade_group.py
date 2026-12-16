"""Finite checks for unsigned Fourier subset readout by rectangular induction.

The tiny induced-module frames use the JM eigensolver and arbitrary complex
gauges. Neither eigensolvers nor full Fourier matrices are gate proposals.
"""
from functools import lru_cache
from itertools import combinations, permutations, zip_longest
from math import sqrt

import numpy as np

if __package__:
    from .one_sided import irreducible_frames, pad, seeds
    from .streaming_induction import shape_of_word, tableaux, young_generator
else:
    from one_sided import irreducible_frames, pad, seeds
    from streaming_induction import shape_of_word, tableaux, young_generator


def plus(a, b):
    return tuple(x+y for x,y in zip_longest(a,b,fillvalue=0))


def templates(m, radix=2):
    """Public equal-area rectangles, their sum and its two-by-two dilation."""
    assert m > 0 and radix >= 2
    heights = [1]
    while heights[-1] < m:
        heights.append(heights[-1]*radix)
    assert heights[-1] == m
    rectangles = tuple(((radix-1)*m//r,)*r for r in heights)
    envelope = ()
    for r in rectangles:
        envelope = plus(envelope,r)
    return rectangles, envelope, tuple(2*w for w in envelope for _ in range(2))


@lru_cache(maxsize=None)
def shuffles(a, b):
    return tuple(combinations(range(a+b),b))


@lru_cache(maxsize=None)
def generators(a, b):
    """Basis stores positions of b first, then carriers a and b."""
    labels = shuffles(sum(a),sum(b))
    d,e = len(tableaux(a)),len(tableaux(b))
    out = []
    for i in range(sum(a)+sum(b)-1):
        op = np.zeros((len(labels),d*e,len(labels),d*e))
        for j,x in enumerate(labels):
            r = sum(y<i for y in x)
            if (i in x) != (i+1 in x):
                y = tuple(i if z==i+1 else i+1 if z==i else z for z in x)
                op[labels.index(y),:,j,:] = np.eye(d*e)
            elif i in x:
                op[j,:,j,:] = np.kron(np.eye(d),young_generator(b,r+1))
            else:
                op[j,:,j,:] = np.kron(young_generator(a,i-r+1),np.eye(e))
        out.append(op.reshape((len(labels)*d*e,)*2))
    return tuple(out)


@lru_cache(maxsize=None)
def frames(a, b):
    return irreducible_frames(sum(a)+sum(b),generators(a,b),seed=191+len(a))


def extend(a, b, outer_a, outer_b):
    """Add deterministic color tails. Each tableau gets a row-order suffix."""
    n = sum(a)+sum(b)
    big = shuffles(sum(outer_a),sum(outer_b))
    end = tuple(range(n+sum(outer_a)-sum(a),sum(outer_a)+sum(outer_b)))
    ids = [big.index(x+end) for x in shuffles(sum(a),sum(b))]
    def carrier(s,t):
        return np.eye(len(tableaux(t)))[:,[tableaux(t).index(pad(s,t,w))
                                          for w in tableaux(s)]]
    return np.kron(np.eye(len(big))[:,ids],np.kron(carrier(a,outer_a),carrier(b,outer_b)))


def padded_frames(a,b,outer_a,outer_b):
    """Return a one-sided extraction with uncompressed padded spectators."""
    n = sum(a)+sum(b)
    embed = extend(a,b,outer_a,outer_b)
    out = {}
    for shape,block in frames(outer_a,outer_b).items():
        for tail in sorted({t[n:] for t in tableaux(shape)}):
            ix = [i for i,t in enumerate(tableaux(shape)) if t[n:]==tail]
            old = shape_of_word(tableaux(shape)[ix[0]][:n])
            ix.sort(key=lambda i:tableaux(old).index(tableaux(shape)[i][:n]))
            out.setdefault(old,[]).append(block[ix] @ embed)
    return {s:np.concatenate(parts,axis=1) for s,parts in out.items()}


def row_shuffle(a,b):
    """Explicit row invariant in the induced module of the two carriers."""
    s = plus(a,b)
    bounds = np.cumsum((0,)+s)
    counts = b+(0,)*(len(s)-len(b))
    ids = [all(sum(lo<=p<hi for p in x)==c
               for lo,hi,c in zip(bounds,bounds[1:],counts))
           for x in shuffles(sum(a),sum(b))]
    def row(shape):
        return np.eye(len(tableaux(shape)))[tableaux(shape).index(seeds(shape)[0])]
    return np.kron(np.array(ids)/sqrt(sum(ids)),np.kron(row(a),row(b)))


def highest_split(a,b,oracle):
    """Prepare the opaque maximal-shape copy and use its inverse on every index."""
    target = plus(a,b)
    row = tableaux(target).index(seeds(target)[0])
    z = oracle[target][row] @ row_shuffle(a,b)
    return np.einsum("ice,c->ei",oracle[target].conj(),z)


def split_digits(g, positions):
    """Unsigned joint subset and the two rank permutations."""
    second = tuple(g[i] for i in positions)
    first = tuple(g[i] for i in range(len(g)) if i not in positions)
    def ranks(w):
        return tuple(sorted(w).index(z) for z in w)
    return tuple(sorted(second)),ranks(first),ranks(second)


@lru_cache(maxsize=None)
def recursive(n):
    """One-sided regular extraction. Interleave the two domain blocks."""
    if n==1:
        return {(1,):np.ones((1,1,1),dtype=complex)}
    a,b = (n+1)//2,n//2
    p = tuple(permutations(range(a)))
    q = tuple(permutations(range(b)))
    digits = [split_digits(g,tuple(range(1,n,2))) for g in permutations(range(n))]
    x = [shuffles(a,b).index(t[0]) for t in digits]
    i = [p.index(t[1]) for t in digits]
    j = [q.index(t[2]) for t in digits]
    blocks = {}
    for mu,left in recursive(a).items():
        for nu,right in recursive(b).items():
            for s,u in frames(mu,nu).items():
                op = u.reshape(len(u),u.shape[1],len(shuffles(a,b)),len(left),len(right))
                data = np.einsum("ijgab,acg,bdg->ijcdg",op[:,:,x],left[:,:,i],right[:,:,j])
                blocks.setdefault(s,[]).append(data.reshape(len(u),-1,len(x)))
    return {s:np.concatenate(v,axis=1) for s,v in blocks.items()}


def rectangle_merge(a,b,c):
    """Split b+c to b,c, merge a with b, then merge each resulting type with c."""
    na,nb,nc = map(sum,(a,b,c))
    n = na+nb+nc
    d,e,f = (len(tableaux(x)) for x in (a,b,c))
    nested = shuffles(na,nb+nc)
    split = highest_split(b,c,frames(b,c)).reshape(-1,e,f,len(tableaux(plus(b,c))))
    out = {}
    for tau,m in frames(a,b).items():
        mat = m.reshape(len(m),m.shape[1],-1,d,e)
        for s,u in frames(tau,c).items():
            outer = u.reshape(len(u),u.shape[1],-1,len(m),f)
            vals = np.zeros((len(u),u.shape[1],m.shape[1],len(nested),d,split.shape[-1]),
                            dtype=complex)
            for i,bc in enumerate(nested):
                for j,y in enumerate(shuffles(nb,nc)):
                    z = tuple(bc[q] for q in y)
                    kept = [r for r in range(n) if r not in z]
                    q = tuple(kept.index(t) for t in bc if t not in z)
                    vals[:,:,:,i] += np.einsum("uvil,ipfg,glw->uvpfw",
                        outer[:,:,shuffles(na+nb,nc).index(z)],
                        mat[:,:,shuffles(na,nb).index(q)],split[j])
            out.setdefault(s,[]).append(vals.reshape(len(u),-1,len(nested)*d*split.shape[-1]))
    return {s:np.concatenate(v,axis=1) for s,v in out.items()}
