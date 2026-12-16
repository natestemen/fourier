"""A direct Fourier-side parity factorization through one hook coupling.

Small dense references. Random independent complex isometries deliberately
obscure the multiplicity coordinates in each of the two orientations.
"""
from functools import lru_cache
from itertools import combinations, permutations
from math import sqrt

import numpy as np

if __package__:
    from .one_sided import irreducible_frames, seed_column, seeds
    from .seed_both import reference
    from .streaming_induction import fourier_basis, tableaux, young_generator
else:
    from one_sided import irreducible_frames, seed_column, seeds
    from seed_both import reference
    from streaming_induction import fourier_basis, tableaux, young_generator


def hook(n,r):
    return (n-r,)+(1,)*r


def standard_modes(n):
    """Rows are the constant mode then simple triangular zero-sum modes."""
    v = np.zeros((n,n))
    v[0] = 1/sqrt(n)
    for i in range(1,n):
        v[i,:i] = 1/sqrt(i*(i+1))
        v[i,i] = -i/sqrt(i*(i+1))
    return v


def adjacent_modes(n):
    """Propagate a running sum by genuinely adjacent two-mode gates."""
    a = np.eye(n)
    for i in range(1,n):
        gate = np.array([[1,-sqrt(i)],[sqrt(i),1]])/sqrt(i+1)
        a[i-1:i+1] = gate @ a[i-1:i+1]
    return a[[n-1,*range(n-1)]]


def exterior_basis(n,k):
    """Rows are the two Young hook bases, columns are sorted subsets."""
    a = standard_modes(n)
    rows,indices = [],[]
    for r in (k-1,k):
        shape = hook(n,r)
        for t in tableaux(shape):
            modes = ([0] if r==k-1 else []) + [i for i,j in enumerate(t) if j!=1]
            rows.append([np.linalg.det(a[np.ix_(modes,s)]) for s in combinations(range(n),k)])
            indices.append((shape,t))
    return np.array(rows),indices


def wedge(g,k):
    """Ordinary point action, with the reordering sign on each subset."""
    sets = tuple(combinations(range(len(g)),k))
    a = np.zeros((len(sets),len(sets)))
    for i,s in enumerate(sets):
        raw = [g[x] for x in s]
        inv = sum(x>y for j,x in enumerate(raw) for y in raw[j+1:])
        a[sets.index(tuple(sorted(raw))),i] = (-1)**inv
    return a


def _conjugate_tableau(t):
    return tuple(t[:i+1].count(x) for i,x in enumerate(t))


def transpose_hook(shape):
    """Signed orthogonal map into the transposed shape in Young's convention."""
    other = tuple(sum(a>=j for a in shape) for j in range(1,shape[0]+1))
    out = np.zeros((len(tableaux(other)),len(tableaux(shape))))
    for j,t in enumerate(tableaux(shape)):
        inv = sum(x>y for i,x in enumerate(t) for y in t[i+1:])
        out[tableaux(other).index(_conjugate_tableau(t)),j] = (-1)**inv
    return other,out


@lru_cache(maxsize=None)
def hook_frame(shape):
    """One oracle for the first hook only. shape -> (carrier,work,input P,input h)."""
    n = sum(shape)
    h = hook(n,n//2-1)
    ops = tuple(np.kron(young_generator(shape,i),young_generator(h,i)) for i in range(1,n))
    x = irreducible_frames(n,ops,seed=7+sum(i*v for i,v in enumerate(shape)))
    return {s:u.reshape(*u.shape[:2],len(tableaux(shape)),len(tableaux(h))) for s,u in x.items()}


@lru_cache(maxsize=None)
def opaque_wedge_frame(shape,seed=0):
    """Build one wedge extractor via hook transpose, then pad and scramble its copy space."""
    n = sum(shape)
    assert n%2==0
    k = n//2
    h = hook(n,k-1)
    mode,_ = exterior_basis(n,k)
    branches = {}
    dh = len(tableaux(h))
    for mu,x in hook_frame(shape).items():
        other = transpose_hook(mu)[0]
        branches[mu] = [np.einsum('marj,ji->mari',x,mode[:dh])]
    # Conjugating the second hook by its sign tensor shifts the *output*
    # shape, so the input factor of arbitrary shape is unchanged.
    _,sh = transpose_hook(h)
    for mu,x in hook_frame(shape).items():
        other,t = transpose_hook(mu)
        y = np.einsum('sm,marj,ji->sari',t,x,sh.T @ mode[dh:],optimize=True)
        branches.setdefault(other,[]).append(y)
    rng = np.random.default_rng(seed+sum(i*v for i,v in enumerate(shape)))
    out = {}
    for mu,lst in branches.items():
        x = np.concatenate(lst,axis=1)
        d = x.shape[1]
        draw = rng.normal(size=(d+2,d))+1j*rng.normal(size=(d+2,d))
        embedding = np.linalg.qr(draw)[0]
        out[mu] = np.einsum('ba,mari->mbri',embedding,x)
    return out


def bend(first,second):
    """Unprepare one CG on half of a Bell, rewire, prepare the reciprocal CG."""
    dmu = first.shape[0]
    dl = second.shape[0]
    state = np.einsum('sm,mapj->sapj',np.eye(dmu)/sqrt(dmu),first.conj())
    pair = np.einsum('sapj,qbsj->qpba',state,second)
    gauge = np.einsum('qp,qpba->ba',np.eye(dl)/sqrt(dl),pair)
    return pair,gauge


def split_fourier(n):
    result = {}
    for i,(shape,_,_) in enumerate(fourier_basis(n)):
        result.setdefault(shape,[]).append(i)
    return result


@lru_cache(maxsize=4)
def controlled_wedge(n):
    """Implement D's underlying signed action, without assembling F_n or permutation columns."""
    ind = split_fourier(n)
    d = len(tuple(combinations(range(n),n//2)))
    total = len(fourier_basis(n))
    out = np.zeros((total,d,total,d),dtype=complex)
    for shape,cols in ind.items():
        for mu,first in opaque_wedge_frame(shape,10).items():
            second = opaque_wedge_frame(mu,21)[shape]
            _,gauge = bend(first,second)
            # Input (P,Q,j), output (R,S,i). The equivalent orientation
            # of the reciprocal frame is (P,second work,R,i).
            sector = np.einsum('saqj,ba,pbri->rsipqj',first,gauge,second.conj(),optimize=True)
            rows = ind[mu]
            out[np.ix_(rows,range(d),cols,range(d))] = sector.reshape(len(rows),d,len(cols),d)
    return out.reshape(total*d,total*d)


def parity(n):
    subsets = tuple(combinations(range(n),n//2))
    e = tuple(range(1,n,2))
    s = np.array([(-1)**len(set(e)&set(x)) for x in subsets])
    a = controlled_wedge(n)[:,subsets.index(e)::len(subsets)]
    return a.conj().T @ (a*np.tile(s,len(fourier_basis(n)))[:,None])


def regular_bell(shape):
    """Bell via four one-sided regular extractions, using random opaque work."""
    n = sum(shape)
    g = tuple(permutations(range(n)))
    v = seed_column(shape)
    lookup = {x:i for i,x in enumerate(g)}
    left = np.array([[v[lookup[tuple(np.argsort(x)[list(y)])]] for y in g] for x in g])
    left /= sqrt(len(g))
    d = len(tableaux(shape))
    rng = np.random.default_rng(2811)
    o = np.linalg.qr(rng.normal(size=(d+1,d))+1j*rng.normal(size=(d+1,d)))[0]
    block = reference(n)[split_fourier(n)[shape]]
    a = np.kron(np.eye(d),o) @ block
    labels = [o[:,tableaux(shape).index(t)] for t in seeds(shape)]
    observed = (a @ left @ a.T).reshape(d,d+1,d,d+1)
    return observed,np.einsum('ij,k,l->ikjl',np.eye(d)/sqrt(d),*labels)


def signed_column(g, column):
    """Subset and the sign for sorting its images, with zero-based labels."""
    images = [g[i] for i in column]
    parity = sum(x > y for i, x in enumerate(images) for y in images[i+1:]) % 2
    return tuple(sorted(images)), (-1)**parity


def hook_orbit(n):
    """Regular extractor with one wedge per code bit and no first-bit CG.

    Dense frames are used solely to verify the signed coding and decoder.
    Each stage retains the old shape and copy coordinates as spectators.
    """
    if __package__:
        from .one_sided import balanced_code
    else:
        from one_sided import balanced_code
    assert n >= 2 and n % 2 == 0
    group = tuple(permutations(range(n)))
    lookup = {s: i for i, s in enumerate(combinations(range(n), n//2))}
    mode, indices = exterior_basis(n, n//2)
    current = None
    for j, column in enumerate(balanced_code(n)):
        encoded = [signed_column(g, column) for g in group]
        ids = [lookup[s] for s, _ in encoded]
        phase = np.array([v for _, v in encoded])
        if j == 0:
            current = {}
            for shape in {h for h, _ in indices}:
                rows = [i for i, (h, _) in enumerate(indices) if h == shape]
                current[shape] = (mode[rows][:, ids]*phase)[:, None, :]
            continue
        layers = {}
        for old, data in current.items():
            for shape, op in opaque_wedge_frame(old, 203+j).items():
                state = np.einsum("aucg,cdg,g->audg", op[:, :, :, ids], data, phase)
                # Zero rows of the spectator space need not be compressed away.
                layers.setdefault(shape, []).append(state.reshape(len(op), -1, len(group)))
        current = {s: np.concatenate(v, axis=1) for s, v in layers.items()}
    return current
