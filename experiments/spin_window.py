"""Terminal-only permutation network and Fourier tails of signed code prefixes.

The permutation trace is classical. The spectral checks enumerate permutation
labels and independently transform the averaged prefix channel into Young
coordinates. No asymptotically fast spin conversion is assumed in these checks.
"""
from functools import lru_cache
from itertools import permutations
from math import factorial

import numpy as np

if __package__:
    from .young_routing import Exchange, split_controls
    from .one_sided import balanced_code
    from .phase_branches import signed_column
    from .seed_both import reference
    from .streaming_induction import fourier_basis, partitions
    from .tableau_characteristics import continuations, dim
else:
    from young_routing import Exchange, split_controls
    from one_sided import balanced_code
    from phase_branches import signed_column
    from seed_both import reference
    from streaming_induction import fourier_basis, partitions
    from tableau_characteristics import continuations, dim


def half(n, b):
    assert b % 2 == 0 and 0 < b <= n
    return Exchange(n-b, b//2, b//2)


def quarters(n, b):
    """Swap the middle quarters by terminal half turns only, plus the b=4 base."""
    if b == 4:
        return (Exchange(n-3, 1, 1, True),)
    assert b >= 8 and b % 8 == 0
    return tuple(half(n, a*(b//4)) for a in (1,3,1,2,3,2,1,3))


@lru_cache(maxsize=1024)
def gather(n, b):
    if b < 4:
        return ()
    child = gather(n, b//2)
    turn = (half(n,b),)
    return child + turn + child + turn + quarters(n,b)


def terminal_route(n, g):
    """Route a binary-sized suffix on the ambient n labels."""
    b = len(g)
    assert b <= n and b > 0 and b & (b-1) == 0
    if b == 1:
        return ()
    def switches(bits):
        return tuple(Exchange(n-b+2*i, 1, 1, bit) for i,bit in enumerate(bits))
    split = split_controls(g)
    unfold = gather(n,b)
    swap = (half(n,b),)
    return (switches(split.before) + unfold + terminal_route(n,split.lower)
            + swap + terminal_route(n,split.upper) + swap
            + unfold[::-1] + switches(split.after))


def prefix_route(n, g):
    """Move the active prefix inside a power-of-two suffix, then restore."""
    assert n % 2 == 0 and 2*len(g) <= n
    b = 1 << (n.bit_length()-1)
    start = b-n//2
    padded = tuple(range(start))+tuple(start+i for i in g)+tuple(range(start+len(g),b))
    turn = (half(n,n),)
    return turn + terminal_route(n,padded) + turn


def prefix_kernel(n, steps, randomize=True):
    """Gram of all signed code prefixes averaged over a common domain shuffle."""
    group = tuple(permutations(range(n)))
    code = balanced_code(n)[:steps]
    y = []
    for g in group:
        state = [signed_column(g, col) for col in code]
        sign = np.prod([s for _,s in state],dtype=int)
        y.append((tuple(x for x,_ in state),sign))
    label = {x:i for i,x in enumerate(sorted({x for x,_ in y}))}
    ids = np.array([label[x] for x,_ in y])
    signs = np.array([s for _,s in y])
    base = (ids[:,None]==ids[None,:])*np.outer(signs,signs)
    if not randomize:
        return base
    pos = {g:i for i,g in enumerate(group)}
    total = np.zeros_like(base)
    for h in group:
        perm = [pos[tuple(g[i] for i in h)] for g in group]
        total += base[np.ix_(perm,perm)]
    return total/len(group)


def transported_projector(n, steps, predicate, randomize=True):
    """Pull a hidden shape test back to the initial Young register."""
    f = reference(n)
    keep = np.array([predicate(s) for s,_,_ in fourier_basis(n)])
    mult = prefix_kernel(n,steps,randomize)
    return f @ ((f[keep].T @ f[keep])*mult) @ f.T


def shifted_sum(shape, sub):
    """Reverse-tableau expansion, independent of skew path enumeration."""
    cells = [(i,j) for i,w in enumerate(sub) for j in range(w)]
    data = {}
    def loop(t):
        if t == len(cells):
            return 1
        i,j = cells[t]
        cap = min(data.get((i-1,j),len(shape))-1,
                  data.get((i,j-1),len(shape)-1))
        total = 0
        for a in range(cap+1):
            data[i,j] = a
            total += (shape[a]-(j-i))*loop(t+1)
        return total
    return loop(0)


def restriction_test(n):
    for shape in map(tuple,partitions(n)):
        side = max(shape[0],len(shape))
        for h in range(1,n+1):
            for sub in map(tuple,partitions(h)):
                c = continuations(shape,sub)
                if not c:
                    continue
                fall = factorial(n)//factorial(n-h)
                assert shifted_sum(shape,sub)*dim(shape) == c*fall
                assert c*fall*factorial(h) <= (2*side)**(2*h)*dim(shape)*dim(sub)


def masked_transform(shape):
    """(F tensor I) V F^T as [new Young, active, idle, old Young]."""
    if __package__:
        from .strip_lift import representation
    else:
        from strip_lift import representation
    n = sum(shape)
    f = reference(n)
    bell_orbit = np.stack([representation(shape, g)
                           for g in permutations(range(1, n+1))]) / np.sqrt(dim(shape))
    return np.einsum("ig,gab,jg->iabj", f, bell_orbit, f.conj(), optimize=True)


def staircase_projection(staircase, cutoff):
    """Project the tensor square onto total side < cutoff by a character sum."""
    if __package__:
        from .strip_lift import representation
    else:
        from strip_lift import representation
    n = sum(staircase)
    small = [tuple(s) for s in partitions(n) if max(len(s),s[0]) < cutoff]
    p = np.zeros((dim(staircase)**2,)*2)
    for g in permutations(range(1, n+1)):
        weight = sum(dim(s)*np.trace(representation(s,g)) for s in small)
        action = representation(staircase,g)
        p += weight*np.kron(action, action)
    return p/factorial(n)


def pad_indices(shape, outer):
    """Carrier embedding by a fixed row-order suffix."""
    if __package__:
        from .streaming_induction import tableaux
    else:
        from streaming_induction import tableaux
    assert len(shape) <= len(outer) and all(x <= y for x,y in zip(shape,outer))
    rows = shape + (0,)*(len(outer)-len(shape))
    suffix = tuple(i+1 for i,w in enumerate(outer) for _ in range(w-rows[i]))
    return [tableaux(outer).index(t+suffix) for t in tableaux(shape)]
