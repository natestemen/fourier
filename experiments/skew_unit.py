"""Enumerative validation of a clustered real skew matrix unit.

Cells use arbitrary offsets and need not have a small outer diagram.
Only the small skew interval and its permutations are enumerated.
"""
from itertools import permutations
from math import factorial, prod, sqrt

import numpy as np

if __package__:
    from .strip_lift import digits, representation
else:
    from strip_lift import digits, representation


def clusters(cells):
    r = len(cells)
    content = [j-i for i,j in cells]
    order = sorted(range(r),key=content.__getitem__)
    labels = [0]*r
    for i,j in zip(order,order[1:]):
        labels[j] = labels[i]+int(content[j]-content[i]>=8*r*r)
    return tuple(labels)


def legal_orders(cells):
    must = [(i,j) for i,(a,b) in enumerate(cells)
            for j,(c,d) in enumerate(cells) if i!=j and a<=c and b<=d]
    return tuple(w for w in permutations(range(len(cells)))
                 if all(w.index(i)<w.index(j) for i,j in must))


def actions(cells,model=False):
    """Real Young action, or the induced model with exact intercluster swaps."""
    r = len(cells)
    orders = legal_orders(cells)
    pos = {w:i for i,w in enumerate(orders)}
    label = clusters(cells)
    content = [j-i for i,j in cells]
    generators = []
    for k in range(r-1):
        gen = np.zeros((len(orders),len(orders)))
        for i,w in enumerate(orders):
            a,b = w[k:k+2]
            z = content[b]-content[a]
            diag = 0. if model and label[a]!=label[b] else 1/z
            gen[i,i] = diag
            other = w[:k]+(b,a)+w[k+2:]
            if other in pos:
                gen[pos[other],i] = sqrt(1-diag**2)
            else:
                assert abs(diag)==1
        generators.append(gen)
    result = {}
    for g in permutations(range(1,r+1)):
        v = np.eye(len(orders))
        for h,i in enumerate(digits(g),1):
            for k in range(h-2,i-2,-1):
                v = generators[k] @ v
        result[g] = v
    return result


def frames(cells):
    """Compute the physical and induced actions, polar, and stable coset coding."""
    d,b = actions(cells),actions(cells,True)
    avg = sum(d[g] @ b[g].T for g in d)/len(d)
    left,sv,right = np.linalg.svd(avg)
    unitary = left @ right
    labels = clusters(cells)
    sizes = [labels.count(i) for i in range(1+max(labels))]
    group_size = prod(factorial(s) for s in sizes)
    seq = tuple(sorted(labels))
    orders = legal_orders(cells)
    base = [w for w in orders if tuple(labels[i] for i in w)==seq]
    ids = [orders.index(w) for w in base]
    tau = {g:mat[np.ix_(ids,ids)] for g,mat in d.items()
           if tuple(seq[i-1] for i in g)==seq}
    assert len(tau)==group_size
    stable = []
    for w in orders:
        ordered = tuple(sorted(w,key=labels.__getitem__))
        stable.append((tuple(w.index(i)+1 for i in ordered),base.index(ordered)))
    return d,b,unitary,sv,tau,stable


def reciprocity(alpha,tau,stable):
    """J[P,order,(i,v)] and the invariant projector on [alpha] x tau."""
    r = sum(alpha)
    d = len(representation(alpha,tuple(range(1,r+1))))
    t = len(next(iter(tau.values())))
    projector = sum(np.kron(representation(alpha,u),mat) for u,mat in tau.items())/len(tau)
    j = np.zeros((d,len(stable),d*t))
    for row,(s,a) in enumerate(stable):
        j[:,row,a::t] = sqrt(d*len(tau)/factorial(r))*representation(alpha,s)
    return j,projector


def split_inverse(alpha,tau,stable,u):
    """Compute the actual coefficient after an inverse QFT and the controlled tau(u)."""
    d = len(representation(alpha,u))
    t = len(tau[u])
    output = np.zeros((d,len(stable),d*t))
    for row,(s,a) in enumerate(stable):
        g = tuple(s[i-1] for i in u)
        coeff = sqrt(d/factorial(sum(alpha)))*representation(alpha,g)
        output[:,row] = np.kron(coeff,tau[u][a:a+1])
    return output


def matrix_unit_block(alpha,d,unitary,tau,stable):
    """Direct group average and implemented success block, both unnormalized."""
    j,projector = reciprocity(alpha,tau,stable)
    real = np.array([representation(alpha,g) for g in d])
    expected = j.shape[0]/len(d)*np.einsum(
        'gpq,gab->pqab',real,np.array(list(d.values())),optimize=True)
    moved = unitary @ j
    success = np.einsum('pai,ij,qbj->pqab',moved,projector,moved,optimize=True)
    return expected,success/sqrt(len(projector))
