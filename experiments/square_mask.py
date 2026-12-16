"""Exact dimensions and a dense toy model for the linear-size square reduction."""
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, permutations
from math import factorial, prod, sqrt

import numpy as np

if __package__:
    from .one_sided import balanced_code, irreducible_frames, slice_generators
    from .streaming_induction import partitions, tableaux, young_generator
    from .strip_lift import representation
else:
    from one_sided import balanced_code, irreducible_frames, slice_generators
    from streaming_induction import partitions, tableaux, young_generator
    from strip_lift import representation


def dimension(shape):
    """Specht dimension from individual hook lengths."""
    return factorial(sum(shape))//prod(
        x-j+sum(y>j for y in shape[i+1:])
        for i,x in enumerate(shape) for j in range(x))


def complement(side,part):
    if len(part)>side or max(part,default=0)>side:
        return None
    return tuple(side-x for x in reversed(part+(0,)*(side-len(part))) if x<side)


def restricted_ratio(side,part):
    other = complement(side,part)
    if other is None:
        return Fraction()
    return Fraction(dimension(other),dimension((side,)*side)*dimension(part))


def content_ratio(side,part):
    n,h = side*side,sum(part)
    factors = prod(n-(i-j)**2 for i,x in enumerate(part) for j in range(x))
    return Fraction(factors*factorial(n-h),factorial(h)*factorial(n))


def two_row_multiplicity(side,t):
    """Difference of adjacent slice multiplicities, by rectangular restriction."""
    counts = [1]+[0]*t
    # Gaussian binomial prod_i (1-z^(side+i))/(1-z^i) to degree t.
    for i in range(1,side+1):
        for j in range(i,t+1):
            counts[j] += counts[j-i]
        for j in range(t,side+i-1,-1):
            counts[j] -= counts[j-side-i]
    return counts[t]-counts[t-1]


def _tensor_action(state,actions):
    for i,op in enumerate(actions):
        state = np.moveaxis(np.tensordot(op,state,axes=(1,i)),0,i)
    return state


def _compressed_mask(side,n):
    """Remove duplicate copies in the restricted square on both Bell halves."""
    blocks = []
    vector = []
    rank = dimension((side,)*side)
    for p in partitions(n):
        p = tuple(p)
        other = complement(side,p)
        if other is not None:
            blocks.append(p)
            vector.extend([sqrt(dimension(other)/rank)]*dimension(p))
    assert abs(np.dot(vector,vector)-1)<1e-12
    return blocks,np.diag(vector)


@lru_cache(maxsize=1)
def toy():
    """n=4, D=3. Effective square restriction and actual correlated column pairs.

    Use the [3,1] prefix inside each square. Its tensor square contains
    all three slice types. This smaller toy has genuine overflow and
    tests the intertwiner without requiring the large production padding.
    """
    n = 4
    group = tuple(permutations(range(1,n+1)))
    rho = (3,1)
    rep = {g:representation(rho,g) for g in group}
    mask_shapes,bell = _compressed_mask(3,n)
    mask = {}
    for g in group:
        z = np.zeros_like(bell)
        i = 0
        for lam in mask_shapes:
            a = representation(lam,g)
            z[i:i+len(a),i:i+len(a)] = a
            i += len(a)
        mask[g] = z
    slice_frame = irreducible_frames(n,slice_generators(n))
    ab = irreducible_frames(n,tuple(np.kron(s,s)
        for s in (young_generator(rho,i) for i in range(1,n))))
    inject = sum(ab[lam][:,0].T.conj() @ v[:,0] for lam,v in slice_frame.items())
    np.testing.assert_allclose(inject.T.conj() @ inject,np.eye(6),atol=1e-12)
    values = tuple(combinations(range(n),2))
    states = []
    for g in group:
        index = [values.index(tuple(sorted(g[i]-1 for i in w))) for w in balanced_code(n)]
        states.append(np.einsum("az,bc,de->abcdez",bell,inject[:,index[0]].reshape(3,3),
                                inject[:,index[1]].reshape(3,3)))
    return np.stack(states,axis=-1),group,mask,rep


def fit(state,j):
    """At n=4, D=3 exactly the trivial and sign branches do not fit."""
    _,group,mask,rep = toy()
    result = state.copy()
    for g in group:
        inv = sum(x>y for i,x in enumerate(g) for y in g[i+1:])
        if inv%2==0:
            result -= _tensor_action(state,[mask[g]]+[rep[g]]*j)/12
    return result


def flattened(state):
    return state.reshape(-1,state.shape[-1])


def gram(state):
    a = flattened(state)
    return a.T.conj() @ a


def polar(state):
    w,v = np.linalg.eigh(gram(state))
    if min(w)<=1e-10:
        raise ArithmeticError("rank loss")
    return (flattened(state) @ ((v/np.sqrt(w)) @ v.T.conj())).reshape(state.shape)


def symmetry_error(state):
    """Compare the raw diagonal action against left multiplication."""
    _,group,mask,rep = toy()
    err = 0.
    for i in range(3):
        s = list(range(1,5))
        s[i],s[i+1] = s[i+1],s[i]
        s = tuple(s)
        expected = [group.index(tuple(s[j-1] for j in g)) for g in group]
        actual = _tensor_action(state,[mask[s]]+[rep[s]]*4+[mask[s]])
        err = max(err,np.max(abs(actual-state[...,expected])))
    return err


def grouped_bells(side,t):
    """Columns are the normalized prefix-shape diagonal tensors, stored sparsely."""
    square = (side,)*side
    groups = {}
    for i,word in enumerate(tableaux(square)):
        prefix = word[:side**2-t]
        shape = tuple(prefix.count(j) for j in range(1,max(prefix,default=0)+1))
        groups.setdefault(shape,[]).append(i)
    columns = np.zeros((len(tableaux(square)),len(groups)))
    for j,sub in enumerate(groups.values()):
        columns[sub,j] = 1/sqrt(len(sub))
    return tuple(groups),columns


def compressed_central_sum(side,columns):
    """Actual diagonal tensor action of the sum of all transpositions."""
    square = (side,)*side
    n = side**2
    answer = np.zeros((columns.shape[1],columns.shape[1]))
    for i in range(1,n):
        tr = young_generator(square,i)
        for j in range(i+1,n+1):
            if j>i+1:
                s = young_generator(square,j-1)
                tr = s @ tr @ s
            answer += columns.T @ (tr**2) @ columns
    return answer


def h_overlap(side,t):
    """Restriction-frame overlap from exact dimensions at two consecutive cuts."""
    def subparts(k):
        return tuple(tuple(p) for p in partitions(k)
                     if len(p)<=side and p[0]<=side)
    left,right = subparts(t),subparts(t-1)
    mat = np.zeros((len(right),len(left)))
    for j,mu in enumerate(left):
        nu = complement(side,mu)
        for i,tau in enumerate(right):
            if len(tau)>len(mu) or any(b>a for a,b in zip(mu,tau)):
                continue
            enlarged = complement(side,tau)
            mat[i,j] = sqrt(dimension(nu)*dimension(tau)
                            /(dimension(enlarged)*dimension(mu)))
    return left,mat
