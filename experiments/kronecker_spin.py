"""Small independent checks for the two-block part of rectangular Kronecker coupling.

The production argument uses a spin Schur circuit. Here we build its
irreducible strings by nullspaces, and compare to actual Young matrices.
"""
from functools import lru_cache
from itertools import combinations
from math import prod, sqrt

import numpy as np
from scipy.linalg import null_space

if __package__:
    from .streaming_induction import shape_of_word, tableaux, young_generator
else:
    from streaming_induction import shape_of_word, tableaux, young_generator


def dim(shape):
    from math import factorial
    return factorial(sum(shape))//prod(
        w-j+sum(v>j for v in shape[i+1:]) for i,w in enumerate(shape) for j in range(w)
    )


def complement(shape,p,r):
    return tuple(r-x for x in reversed(shape+(0,)*(p-len(shape))) if x<r)


@lru_cache(maxsize=None)
def levels(p,r):
    """Increasing particle order, with the partition recovered in decreasing order."""
    result = [[] for _ in range(p*r+1)]
    for sites in combinations(range(p+r),p):
        shape = tuple(x-i for i,x in reversed(tuple(enumerate(sites))) if x>i)
        result[sum(shape)].append(shape)
    return tuple(map(tuple,result))


def spin_up(p,r,k):
    """Exterior derivative of the spin-(p+r-1)/2 raising matrix."""
    lower,upper = levels(p,r)[k:k+2]
    a = np.zeros((len(upper),len(lower)))
    for i,mu in enumerate(lower):
        sites = [x+p-j-1 for j,x in enumerate(mu+(0,)*(p-len(mu)))]
        for j,x in enumerate(sites):
            if x+1 in sites or x+1>=p+r:
                continue
            nu = list(mu+(0,)*(p-len(mu)))
            nu[j] += 1
            a[upper.index(tuple(filter(bool,nu))),i] = sqrt((x+1)*(p+r-1-x))
    return a


def edge_frames(p,r,k):
    """Both physical Bell embeddings, derived independently from dimensions."""
    lower,upper = levels(p,r)[k:k+2]
    edges = [(i,j) for i,mu in enumerate(lower) for j,nu in enumerate(upper)
             if all(x<=y for x,y in zip(mu,nu)) and len(mu)<=len(nu)]
    a,b = np.zeros((len(edges),len(lower))),np.zeros((len(edges),len(upper)))
    for t,(i,j) in enumerate(edges):
        mu,nu = lower[i],upper[j]
        a[t,i] = sqrt(dim(complement(nu,p,r))/dim(complement(mu,p,r)))
        b[t,j] = sqrt(dim(mu)/dim(nu))
    return a,b


def spin_strings(p,r):
    """Choose one common real copy gauge along each SU(2) ladder."""
    n = p*r
    for j in range(1+n//2):
        basis = np.ones((1,1)) if not j else null_space(spin_up(p,r,j-1).T)
        if not basis.shape[1]:
            continue
        string = {}
        for k in range(j,n//2+1):
            string[k] = basis
            if k<n//2:
                basis = spin_up(p,r,k) @ basis/sqrt((k+1-j)*(n-k-j))
        # Raising to near the top amplifies roundoff from lower spins.
        # A pi x-rotation on the wedge flips the sites with phase i**n.
        for k in range(n//2+1,n-j+1):
            order = [levels(p,r)[n-k].index(complement(mu,p,r)) for mu in levels(p,r)[k]]
            string[k] = (-1)**j*string[n-k][order]
        yield j,string


def bells(p,r,k):
    """Diagonal tensors are stored by their diagonal entries only."""
    keys = levels(p,r)[k]
    words = tableaux((r,)*p)
    a = np.zeros((len(words),len(keys)))
    for t,word in enumerate(words):
        a[t,keys.index(shape_of_word(word[:k]))] = 1
    return a/np.linalg.norm(a,axis=0)


def physical_frame(p,r):
    """Orthonormal differences across cuts, with no boundary tag at input."""
    n = p*r
    bell = [bells(p,r,k) for k in range(n+1)]
    frame,indices = [],[]
    for j,string in spin_strings(p,r):
        for k,v in string.items():
            if not j and k!=n:
                continue
            line = bell[k] @ v
            if j:
                line -= bell[k+1] @ (bell[k+1].T @ line)
                line /= sqrt(j*(n+1-j)/((k+1)*(n-k)))
            for copy in range(line.shape[1]):
                frame.append(line[:,copy])
                indices.append((j,k,copy))
    return np.array(frame).T,indices


def young_line(n,j,k):
    """Unique positive H_k line from the actual adjacent Young generators."""
    shape = (n-j,j) if j else (n,)
    basis = tableaux(shape)
    active = [i for i,w in enumerate(basis) if w[:k]==(1,)*k]
    out = np.zeros(len(basis))
    if len(active)==1:
        out[active[0]] = 1
    else:
        gram = sum(np.eye(len(active))-young_generator(shape,i)[np.ix_(active,active)]
                   for i in range(k+1,n))
        vals,vec = np.linalg.eigh(gram)
        assert np.count_nonzero(vals<1e-9)==1
        out[active] = abs(vec[:,0])
    if j:
        out *= [w[k]==2 for w in basis]
        out /= np.linalg.norm(out)
    return out


def reduced_matrix(shape,swaps):
    result = np.eye(len(tableaux(shape)))
    for i in swaps:
        result = young_generator(shape,i) @ result
    return result


def compare_actions(p,r,swaps):
    """Compare every matrix element across all cuts and copies, including signs."""
    n = p*r
    a,idx = physical_frame(p,r)
    observed = a.T @ (reduced_matrix((r,)*p,swaps)**2) @ a
    target = np.zeros_like(observed)
    for j,c in {(j,c) for j,k,c in idx}:
        group = [l for l,(u,k,v) in enumerate(idx) if (u,v)==(j,c)]
        lines = np.stack([young_line(n,j,idx[l][1]) for l in group],axis=1)
        rep = reduced_matrix((n-j,j) if j else (n,),swaps)
        target[np.ix_(group,group)] = lines.T @ rep @ lines
    return observed,target
