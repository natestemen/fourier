"""Small exact sign identities and routing witnesses for the fixed parity phase."""
from itertools import permutations
from math import comb
import numpy as np

if __package__:
    from .crossed_rectangles import Rectangles
    from .hahn_circuit import exterior, hahn_matrix
    from .mask_phase import alternating, image, sign, permutation
    from .square_recoupling import kernel
else:
    from crossed_rectangles import Rectangles
    from hahn_circuit import exterior, hahn_matrix
    from mask_phase import alternating, image, sign, permutation
    from square_recoupling import kernel


def matching_code(n):
    """Disjoint swaps of the even mask, with the final point at the zero code."""
    if n<3 or n%2==0:
        raise ValueError('need odd n >= 3')
    b = (n-1).bit_length()
    all_bits = (1<<b)-1
    labels = [u for i in range(1,1+n//2) for u in (i,all_bits^i)]+[0]
    return tuple(sum(((x>>bit)&1)<<i for i,x in enumerate(labels)) for bit in range(b))


def mask_edges(n,mask):
    """Factor a mask and its complement bit using two translated alternating masks."""
    if n%2==0:
        raise ValueError('need odd n')
    flip = mask.bit_count()%2
    delta = mask ^ (((1<<n)-1)*flip)
    edges = [[],[]]
    bit = 0
    for i in range(n-1):
        bit ^= (delta>>i)&1
        if bit:
            edges[i%2].append(i)
    assert bit==delta>>(n-1)
    return flip,tuple(tuple(a) for a in edges)


def two_sign(g,mask,column):
    n = len(g)
    flip,edges = mask_edges(n,mask)
    e = alternating(n)
    out = (-1)**(flip*column.bit_count())
    for layer in edges:
        out *= sign(g,image(permutation(n,layer),e),column)
    return out


def debruijn_column(b):
    """Directed de Bruijn circuit with just the all-zero edge removed."""
    if b<2:
        raise ValueError('need b >= 2')
    mask = (1<<(b-1))-1
    nxt = [0]*(mask+1)
    nxt[0] = 1
    stack,rev = [0],[]
    while stack:
        v = stack[-1]
        if nxt[v]<2:
            stack.append(((v<<1)|nxt[v]) & mask)
            nxt[v]+=1
        else:
            rev.append(stack.pop())
    tour = rev[::-1]
    return sum((x&1)<<i for i,x in enumerate(tour[1:]))


def shifts(b):
    n = (1<<b)-1
    x = debruijn_column(b)
    return tuple(((x<<j)|(x>>(n-j))) & ((1<<n)-1) for j in range(b))


def split_rectangular(case):
    """Exterior power of the parity-conjugated Hahn matrix in the project gauge."""
    h = hahn_matrix(case.lattice)
    sign0 = (-1)**(case.p*case.lattice.shift-comb(case.p,2))
    return sign0*exterior((h * (-1.)**np.arange(len(h))) @ h.T,case.p)


def split_direct(case):
    """Actual independent crossing in the subgroup frame, including every sign."""
    ins,outs,cross = kernel(*case.margins)
    rows = {a.t:i for i,a in enumerate(outs)}
    order = [rows[case.outgoing(x)] for x in case.subsets()]
    cross = cross[order]
    return (cross * np.array([(-1)**sum(x[0]) for x in ins])) @ cross.T


def witness(n,cut=None,width=None):
    """Return normalized coefficients w_{ij} of the weighted sum of right swaps."""
    if (cut is None)==(width is None):
        raise ValueError("choose one witness")
    i,j = np.triu_indices(n,1)
    coeff = np.zeros((n,n))
    coeff[i,j] = (np.maximum(cut-j,0) if width is None else np.maximum(width+1-j+i,0))
    return coeff/coeff.sum()


def layer_change(w,i):
    perm = np.arange(len(w))
    perm[i],perm[i+1] = i+1,i
    a = w+w.T
    return np.abs(a-a[np.ix_(perm,perm)]).sum()/2


def query_change(w,mask):
    a = np.array([mask>>i & 1 for i in range(len(w))])
    return 2*w[a[:,None]!=a[None,:]].sum()


def crossing_moments(w):
    """Exact first and second moments on the target via pairwise intersections."""
    n,k = len(w),len(w)//2
    i,j = np.indices((n,n))
    v = np.where((i+j)%2==1,w,0)
    alpha = 1-v.sum()
    same = (v*v).sum()
    incident = (np.square(v.sum(0)+v.sum(1))).sum()-2*same
    disjoint = v.sum()**2-same-incident
    mu2 = -k/comb(n,2)
    mu4 = comb(k,2)/comb(n,4) if n>=4 else 0.
    return alpha,alpha+mu2*v.sum(),same+mu2*incident+mu4*disjoint


def direct_moments(w):
    """Compute the actual right action on the signed permutation vector."""
    n = len(w)
    e = alternating(n)
    group = tuple(permutations(range(n)))
    index = {g:i for i,g in enumerate(group)}
    vec = np.array([sign(g,e,e) for g in group],dtype=float)/np.sqrt(len(group))
    out = np.zeros_like(vec)
    for i,j in zip(*np.nonzero(w),strict=True):
        swap = list(range(n))
        swap[i],swap[j] = j,i
        out += w[i,j]*vec[[index[tuple(g[p] for p in swap)] for g in group]]
    return vec,out
