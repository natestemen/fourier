"""Dense checks of one-sided extraction, a signed seed and fixed CG padding.

The small Clebsch--Gordan frames here use numerical eigenspaces. They
validate the reduction and do not constitute efficient CG circuits.
"""
from collections import deque
from functools import lru_cache
from itertools import combinations, permutations, product
from math import factorial, prod, sqrt

import numpy as np

if __package__:
    from .pieri_stream import transpose
    from .streaming_induction import (partitions, shape_of_word, tableau_contents,
                                     tableaux, young_generator)
else:
    from pieri_stream import transpose
    from streaming_induction import (partitions, shape_of_word, tableau_contents,
                                     tableaux, young_generator)


def seeds(shape):
    row = tuple(i for i,h in enumerate(shape,1) for _ in range(h))
    column = tuple(i for h in transpose(shape) for i in range(1,h+1))
    return row,column


def _perms(lengths):
    starts = list(np.cumsum((0,)+tuple(lengths)))
    for chunks in product(*(permutations(range(x,y)) for x,y in zip(starts,starts[1:]))):
        yield tuple(index for chunk in chunks for index in chunk)


def seed_column(shape):
    """Enumerate the signed row-by-column orbit in lexicographic order."""
    n = sum(shape)
    rows = tuple((i,j) for i,h in enumerate(shape) for j in range(h))
    columns = sorted(rows,key=lambda pair:pair[::-1])
    w = tuple(rows.index(z) for z in columns)
    entries = {}
    amp = 1/sqrt(prod(factorial(x) for x in shape+transpose(shape)))
    for k in _perms(transpose(shape)):
        sign = (-1)**sum(x > y for j,x in enumerate(k) for y in k[j+1:])
        for h in _perms(shape):
            key = tuple(h[w[i]] for i in k)
            assert key not in entries
            entries[key] = sign*amp
    return np.array([entries.get(g,0.) for g in permutations(range(n))])


def balanced_code(n):
    """Bit slices of n distinct labels, each slice of weight floor(n/2)."""
    if n <= 1:
        return ()
    width = (n-1).bit_length()
    mask = 2**width-1
    # For odd n reserve zero, pairing the nonzero low codes first.
    start = n%2
    codes = [0]*start+[x for i in range(start,start+n//2) for x in (i,mask-i)]
    assert len(set(codes)) == n
    return tuple(tuple(i for i,x in enumerate(codes) if (x>>j)&1) for j in range(width))


def fixed_pair(n):
    profile = tuple(n//i for i in range(1,n+1))
    total = max(2*n,sum(profile))
    total += total%2
    first = (profile[0]+total-sum(profile),)+profile[1:]
    return first,(total//2,total//2)


def pad(shape,outer,word):
    if len(shape)>len(outer) or any(x>y for x,y in zip(shape,outer)):
        raise ValueError("shape does not fit")
    return word+tuple(i for i,x in enumerate(outer,1)
                      for _ in range(x-(shape[i-1] if i<=len(shape) else 0)))


def slice_generators(n):
    items = tuple(combinations(range(n),n//2))
    lookup = {w:i for i,w in enumerate(items)}
    ops = []
    for i in range(n-1):
        target = [lookup[tuple(sorted(i+1 if x==i else i if x==i+1 else x
                                   for x in w))] for w in items]
        ops.append(np.eye(len(items))[:,target])
    return tuple(ops)


def _haar(d,rng):
    return np.linalg.qr(rng.standard_normal((d,d))+1j*rng.standard_normal((d,d)))[0]


def irreducible_frames(n,ops,seed=17):
    """Young frames in an arbitrary unitary module with a random complex copy gauge."""
    rng = np.random.default_rng(seed)
    dim = len(ops[0])
    zero = np.zeros((dim,dim))
    jm = [zero]
    for op in ops:
        jm.append(op @ jm[-1] @ op+op)
    eye = np.eye(dim)
    frames = {}
    for part in partitions(n):
        shape = tuple(part)
        words = tableaux(shape)
        z = words[0]
        ref = tableau_contents(z)
        loss = sum((a-c*eye) @ (a-c*eye) for a,c in zip(jm,ref,strict=True))
        eigen,v = np.linalg.eigh(loss)
        start = v[:,eigen<1e-8]
        if start.shape[1] == 0:
            continue
        images = {z:start @ _haar(start.shape[1],rng)}
        todo = deque([z])
        while todo:
            u = todo.popleft()
            contents = tableau_contents(u)
            for j,op in enumerate(ops):
                a = 1/(contents[j+1]-contents[j])
                w = u[:j]+(u[j+1],u[j])+u[j+2:]
                if abs(a) < 1 and w not in images:
                    images[w] = (op @ images[u]-a*images[u])/sqrt(1-a*a)
                    todo.append(w)
        frames[shape] = np.stack([images[w].T.conj() for w in words])
    basis = np.vstack([a.reshape(-1,dim) for a in frames.values()])
    np.testing.assert_allclose(basis @ basis.T.conj(),eye,rtol=0,atol=2e-12)
    return frames


@lru_cache(maxsize=None)
def slice_cg(n,shape):
    ops = tuple(np.kron(young_generator(shape,i+1),g)
                for i,g in enumerate(slice_generators(n)))
    return irreducible_frames(n,ops)


@lru_cache(maxsize=None)
def padded_slice_cg(n,shape):
    """Actually couple one fixed large pair, reporting only the first n labels."""
    a,b = fixed_pair(n)
    size = sum(a)
    ia = [tableaux(a).index(pad(shape,a,t)) for t in tableaux(shape)]
    slice_size = len(slice_generators(n)[0])
    qbits = np.zeros((len(tableaux(b)),slice_size),dtype=complex)
    for beta,frame in irreducible_frames(n,slice_generators(n)).items():
        assert frame.shape[1] == 1
        for j,t in enumerate(tableaux(beta)):
            qbits[tableaux(b).index(pad(beta,b,t))] = frame[j,0]
    embed = np.kron(np.eye(len(tableaux(a)))[:,ia],qbits)
    ops = tuple(np.kron(young_generator(a,i),young_generator(b,i)) for i in range(1,size))
    result = {}
    for mu,frame in irreducible_frames(size,ops).items():
        for suffix in sorted({t[n:] for t in tableaux(mu)}):
            ix = [i for i,t in enumerate(tableaux(mu)) if t[n:]==suffix]
            old = shape_of_word(tableaux(mu)[ix[0]][:n])
            ix.sort(key=lambda i:tableaux(old).index(tableaux(mu)[i][:n]))
            result.setdefault(old,[]).append(frame[ix] @ embed)
    return {s:np.concatenate(entries,axis=1) for s,entries in result.items()}


def one_sided(n,padded=False):
    """Return shape -> array indexed by tableau, opaque work, permutation."""
    group = tuple(permutations(range(n)))
    lookup = {w:i for i,w in enumerate(combinations(range(n),n//2))}
    current = {(n,):np.ones((1,1,len(group)),dtype=complex)}
    primitive = padded_slice_cg if padded else slice_cg
    for column in balanced_code(n):
        ids = [lookup[tuple(sorted(g[i] for i in column))] for g in group]
        nxt = {}
        for old,v in current.items():
            for shape,frame in primitive(n,old).items():
                op = frame.reshape(len(frame),frame.shape[1],len(v),len(lookup))
                data = np.einsum("abcg,cdg->abdg",op[:,:,:,ids],v)
                nxt.setdefault(shape,[]).append(data.reshape(len(frame),-1,len(group)))
        current = {k:np.concatenate(v,axis=1) for k,v in nxt.items()}
    return current


def decode(n,blocks):
    """Good block after resetting the first index, inversion and seed cleanup."""
    group = tuple(permutations(range(n)))
    pos = {g:i for i,g in enumerate(group)}
    inv = [pos[tuple(np.argsort(g))] for g in group]
    rows = []
    for part in partitions(n):
        shape = tuple(part)
        block = blocks[shape]
        row,col = (tableaux(shape).index(z) for z in seeds(shape))
        erased = block[row] @ seed_column(shape)
        assert abs(np.linalg.norm(erased)-1) < 2e-12
        fixed = block[col].T.conj()
        # The second sample exposes Q, with the same L(C) on every branch.
        second = np.einsum("b,abg->ag",erased.conj(),block)
        # Each saved P gives a separate block of output rows.
        rows.extend((second[:,inv] @ fixed) @ first for first in block)
    return np.vstack(rows)
