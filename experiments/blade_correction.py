"""Small independent checks of the two-factor correction and vacuum predictor.

The Fourier matrices here are dense references. The proposed circuit uses a
tableau Bell pair for the split and row syndromes for the matching support.
"""
from functools import lru_cache
from itertools import permutations, product
from math import comb

import numpy as np

if __package__:
    from .blade_weak import transport, templates, recover_h
    from .streaming_induction import fourier_basis, tableaux
    from .seed_both import reference
else:
    from blade_weak import transport, templates, recover_h
    from streaming_induction import fourier_basis, tableaux
    from seed_both import reference


def factorization(n):
    """Compare the tableau split with every literal xy^-1 fiber."""
    labels = fourier_basis(n)
    index = {w:i for i,w in enumerate(labels)}
    group = list(permutations(range(n)))
    ids = {g:i for i,g in enumerate(group)}
    size = len(group)
    j = np.zeros((size,size,size))
    for col,(lam,p,q) in enumerate(labels):
        ts = tableaux(lam)
        for t in ts:
            j[index[lam,p,t],index[lam,q,t],col] = 1/np.sqrt(len(ts))
    f = reference(n)
    actual = np.einsum('ix,jy,ijc,cg->xyg',f.conj(),f.conj(),j,f,optimize=True)
    expected = np.zeros_like(j)
    for row,g in enumerate(group):
        for b,y in enumerate(group):
            a = ids[tuple(g[t] for t in y)]
            expected[a,b,row] = 1/np.sqrt(size)
    return actual.reshape(size**2,size),expected.reshape(size**2,size),group


def quotient_signal(n,bad):
    """Coherent compression with systematic errors and independent complements."""
    split,_,group = factorization(n)
    masks = np.array([[v%2 for v in g] for g in group])
    noisy = masks.copy()
    noisy[::3,:] ^= 1
    for i in bad:
        noisy[i] = np.roll(noisy[i],1)
    phase = (-1.)**(noisy @ noisy.T).reshape(-1)
    truth = (-1.)**masks[:,1::2].sum(axis=1)
    block = split.conj().T @ (phase[:,None]*split)
    return block,truth


def majority_wrong(b,l):
    p = (1-abs(b))/2
    return sum(comb(l,i)*p**i*(1-p)**(l-i) for i in range(l//2+1,l+1))


def walk_error(b,l):
    """Literal controlled walks and majority phase on one two-dimensional sector."""
    assert l%2 == 1
    z = np.sqrt(max(0.,1-b*b))
    r = np.array([[b,z],[z,-b]])
    w = np.diag([1,-1]) @ r
    # The signed Hadamard test has Kraus operators (I +/- W)/2.
    k = [(np.eye(2)+s*w)/2 for s in (1,-1)]
    good = np.zeros(2)
    for word in product((0,1),repeat=l):
        a = np.eye(2)
        for bit in word:
            a = k[bit] @ a
        good += (1 if sum(word)*2 < l else -1)*(a.T @ a)[:,0]
    # The walk with all tests uncomputed is unitary, including any leakage.
    return np.sqrt(max(0.,2-2*np.sign(b)*good[0]))


@lru_cache(maxsize=16)
def schedule(n):
    assert n%16 == 0
    return tuple(tuple((a+2*i,a+2*((i+s)%8)+1)
                       for a in range(0,n,16) for i in range(8))
                 for s in range(8))


def quadratic(m, packet, u):
    mask = [i%2 for i in range(len(m))]
    for i,(a,b) in enumerate(packet):
        if u>>i & 1:
            mask[a] ^= 1
            mask[b] ^= 1
    return sum(mask[i]*mask[j] for i,j in enumerate(m) if i<j) % 2


def cube_correction(values,target,directions):
    """Three binary derivatives, allowing coincident directions."""
    answer = 0
    for u in range(1,8):
        addr = target
        for j,d in enumerate(directions):
            if u>>j & 1:
                addr ^= d
        answer ^= values[addr]
    return answer


def row_supports(m,packet,literal=False):
    """Evaluate quadratic at basis points, or use sparse incidence directly."""
    if literal:
        values = {0:quadratic(m,packet,0)}
        for i in range(len(packet)):
            values[1<<i] = quadratic(m,packet,1<<i)
        return [{j for j in range(len(packet)) if
                 values[0]^values[1<<i]^values[1<<j]^
                 quadratic(m,packet,(1<<i)^(1<<j))} for i in range(len(packet))]
    bins = {v:i for i,pair in enumerate(packet) for v in pair}
    return [{bins[m[u]]}^{bins[m[v]]} for u,v in packet]


def voted_matching(m,literal=False):
    votes = [{} for _ in m]
    for packet in schedule(len(m)):
        supports = row_supports(m,packet,literal)
        for pair,idx in zip(packet,supports,strict=True):
            for i in pair:
                for k in idx:
                    for j in packet[k]:
                        votes[i][j] = votes[i].get(j,0)+1
    return tuple(max(v,key=v.get,default=-1) for v in votes),votes


def max_traffic(m):
    count = {}
    for i,j in enumerate(m):
        key = i//16,j//16
        count[key] = count.get(key,0)+1
    return max(count.values())


def decode(h,literal=False):
    ms = [transport(p,h) for p in templates(len(h))]
    return recover_h(*(voted_matching(m,literal)[0] for m in ms))


def traffic_bound(n):
    b = n//16
    return (comb(b,2)*6*comb(16,3)**2/((n-1)*(n-3)*(n-5))
            + b*3*comb(16,4)/((n-1)*(n-3)))
