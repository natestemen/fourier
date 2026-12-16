"""Dense validation of staircase Majoranas and sparse corner frames.

The reference enumerates only small representations. The sparse frame
routine stores each row as a list of weights to check the wiring bounds.
"""
from functools import lru_cache
from itertools import combinations
from math import comb, prod, sqrt

import numpy as np

if __package__:
    from .streaming_induction import tableaux, young_generator
    from .strip_lift import representation
else:
    from streaming_induction import tableaux, young_generator
    from strip_lift import representation


def gram(k):
    gaps = np.subtract.outer(np.arange(k), np.arange(k))
    return -1.0/(4*gaps*gaps-1)


def kron(items):
    out = np.ones((1,1))
    for x in items:
        out = np.kron(out,x)
    return out


def gamma(k):
    z = np.diag([1.,-1.])
    x = np.array([[0.,1.],[1.,0.]])
    y = np.array([[0.,-1j],[1j,0.]])
    m = k//2
    arr = [kron([z]*j+[p]+[np.eye(2)]*(m-j-1)) for j in range(m) for p in (x,y)]
    if k%2:
        arr.append(kron([z]*m))
    return np.array(arr)


def staircase(k):
    return tuple(range(k,0,-1))


@lru_cache(maxsize=None)
def generators(k):
    shape = staircase(k)
    dim = 2**(k//2)
    last = np.einsum("ij,jab->iab",np.linalg.cholesky(gram(k)),gamma(k))
    words = tableaux(shape)
    c = np.zeros((dim*len(words),dim*len(words)),dtype=complex)
    for i,w in enumerate(words):
        c[i*dim:(i+1)*dim,i*dim:(i+1)*dim] = last[w[-1]-1]
    result = [c]
    for i in range(sum(shape)-1,0,-1):
        s = np.kron(young_generator(shape,i),np.eye(dim))
        c = s @ c @ s
        result.append(c)
    return tuple(reversed(result))


def action(k,g):
    return np.kron(representation(staircase(k),tuple(x+1 for x in g)),np.eye(2**(k//2)))


def mask(k,subset):
    ops = generators(k)
    u = np.eye(len(ops[-1]))
    for i in sorted(subset):
        u = u @ ops[i]
    return u


def terminal_mask(k,subset):
    """Bisect a suffix, rotate its leading half to the end, then undo."""
    n = sum(staircase(k))
    c = generators(k)[-1]
    eye = np.eye(len(c))

    def visit(bits):
        b = len(bits)
        if b==1:
            return c if bits[0] else eye
        h = b//2
        perm = list(range(n-b))+list(range(n-h,n))+list(range(n-b,n-h))
        rot = action(k,perm)
        return rot.T @ visit(bits[:h]) @ rot @ visit(bits[h:])

    return visit([i in subset for i in range(n)])


def corner_pairs(k):
    """Disjoint cover by distance-one edges and coarsest separated box pairs."""
    cap = 1 << (k-1).bit_length()
    w = 1
    while w<cap:
        for i in range(0,k,w):
            for j in (i+2*w,i+3*w):
                if j>=k or j//(2*w)-i//(2*w)>1:
                    continue
                yield i,j,w
        w *= 2


def sparse_frame(k,degree):
    """Return rows of the nonnegative-series/Haar Gram factor."""
    rows = [dict() for _ in range(k)]
    slack = np.ones(k)
    size = 0

    def put(values):
        nonlocal size
        for i,x in values:
            if x:
                rows[i][size] = x
        size += 1

    def haar(mass,scale):
        if len(mass)<2:
            return
        h = len(mass)//2
        left,right = mass[:h],mass[h:]
        a,b = (sum(x for _,x in side) for side in (left,right))
        if a*b:
            put([(i,scale*val*sqrt(b/(a*(a+b)))) for i,val in left]
                +[(i,-scale*val*sqrt(a/(b*(a+b)))) for i,val in right])
        haar(left,scale)
        haar(right,scale)

    for i in range(k-1):
        put([(i,sqrt(1/3)),(i+1,-sqrt(1/3))])
        slack[i:i+2] -= 1/3
    for i,j,w in corner_pairs(k):
        d = j+w-1-i
        for ell in range(degree+1):
            for s in range(ell+1):
                # Scale powers before evaluating to avoid large integers.
                left = [(a,((a-i)/w)**s) for a in range(i,min(i+w,k))]
                right = [(a,((j+w-1-a)/w)**(ell-s)) for a in range(j,min(j+w,k))]
                a,b = (sum(x for _,x in side) for side in (left,right))
                if not a*b:
                    continue
                c = 0.5*comb(ell,s)*((2*w/(2*d-1))**ell/(2*d-1)
                                     -(2*w/(2*d+1))**ell/(2*d+1))
                p = [(u,x/a) for u,x in left]
                q = [(u,x/b) for u,x in right]
                weight = c*a*b
                scale = sqrt(weight)
                put([(u,scale*x) for u,x in p]+[(u,-scale*x) for u,x in q])
                haar(p,scale)
                haar(q,scale)
                for u,x in p+q:
                    slack[u] -= weight*x
    for i,z in enumerate(slack):
        put([(i,sqrt(z))])
    return rows,size


def frame_gram(rows):
    return np.array([[sum(x*b.get(c,0.) for c,x in a.items())
                      for b in rows] for a in rows])


def fperm(p):
    """Fermionic permutation matrix for a source-to-target address vector."""
    n = len(p)
    u = np.zeros((1<<n,1<<n))
    for source in range(1<<n):
        occ = [p[i] for i in range(n) if (source>>(n-1-i))&1]
        target = sum(1<<(n-1-i) for i in occ)
        u[target,source] = (-1)**sum(a>b for i,a in enumerate(occ) for b in occ[i+1:])
    return u


def bell_prefix(k,shape):
    """Purify all occurrences of a prescribed ordinary prefix."""
    words = tableaux(staircase(k))
    m = sum(shape)
    d = 2**(k//2)
    tails = sorted({w[m:] for w in words if w[:m]==tableaux(shape)[0]})
    if not tails:
        raise ValueError("shape outside staircase")
    v = np.zeros((len(words)*d,len(tails)*d,len(tableaux(shape))))
    for p,w in enumerate(tableaux(shape)):
        for j,t in enumerate(tails):
            row = words.index(w+t)
            v[row*d:(row+1)*d,j*d:(j+1)*d,p] = np.eye(d)/sqrt(d*len(tails))
    return v


def mask_bell_gram(k,shape):
    j = bell_prefix(k,shape)
    cols = []
    for l in range(sum(shape)+1):
        for y in combinations(range(sum(shape)),l):
            block = np.einsum("ab,bcp->acp",mask(k,y),j)
            cols.append(block.reshape(-1,j.shape[-1]))
    matrix = np.column_stack(cols)
    return matrix.conj().T @ matrix


def strict_children(shape):
    for i,w in enumerate(shape):
        if i+1==len(shape) or w>shape[i+1]+1:
            yield shape[:i]+((w-1,) if w>1 else ())+shape[i+1:]


@lru_cache(maxsize=None)
def shifted_paths(outer,inner=()):
    if outer==inner:
        return 1
    if len(inner)>len(outer) or any(u<v for u,v in zip(outer,inner)):
        return 0
    return sum(shifted_paths(v,inner) for v in strict_children(outer))


def spin_weight(k,beta):
    n = k*(k+1)//2
    return prod(n-j*(j+1)//2 for b in beta for j in range(b))


def ratio_product(k,beta):
    """Equation (9) using integer arithmetic and no shifted recurrences."""
    from math import factorial
    return prod(factorial(k+b)//factorial(k-b)//2 for b in beta)


def blade(ops,s):
    """Increasing Clifford monomial; bit i controls the zero-based axis i."""
    u = np.eye(len(ops[0]))
    for i,c in enumerate(ops):
        if s>>i&1:
            u = u @ c
    return u


def walsh_sign(n,y):
    if n%2:
        raise ValueError("the full Clifford matrix factor needs even n")
    weight = y.bit_count()
    flipped = n-weight if weight%2 else weight
    return (-1)**(n//4+comb(flipped,2))


def spin_bell(n):
    """Columns vec(gamma_S)/sqrt(d) by the binary mask circuit, row index first."""
    if n%2:
        raise ValueError("odd axis count")
    d = 1 << (n//2)
    u = np.zeros((d*d,d*d),dtype=complex)
    for s in range(1<<n):
        a = b = parity = phase = 0
        for j in reversed(range(n//2)):
            x,z = (s>>(2*j))&1,(s>>(2*j+1))&1
            bit = n//2-j-1
            a |= (x^z)<<bit
            b |= (z^parity)<<bit
            phase += z
            parity ^= x^z
        for v in range(d):
            u[(v^a)*d+v,s] = 1j**phase*(-1)**((b&v).bit_count())/sqrt(d)
    return u


@lru_cache(maxsize=None)
def swap_factor(k,n):
    """Spectral implementation for small systems using the joint sign projectors."""
    c = generators(k)[:n]
    explicit = gamma(n)
    duals = [np.kron(a,b) for a,b in zip(c,explicit,strict=True)]
    eye = np.eye(len(duals[0]))
    result = np.zeros_like(duals[0],dtype=complex)
    for y in range(1<<n):
        p = eye
        for i,a in enumerate(duals):
            p = p @ ((eye+(-1)**((y>>i)&1)*a)/2)
        result += walsh_sign(n,y)*p
    return result


def spin_lifts(axes):
    n = len(axes)
    parity = 1j**(n//2)*blade(axes,(1<<n)-1)
    return tuple(1j*parity @ (a-b)/sqrt(2) for a,b in zip(axes,axes[1:]))


def complementary_actions(k,n):
    """T_i = S_i^dagger R_i on the staircase, with the same spin lift on each side."""
    ops = spin_lifts(generators(k)[:n])
    return tuple(op.conj().T @ np.kron(young_generator(staircase(k),i+1),np.eye(2**(k//2)))
                 for i,op in enumerate(ops))


def example_isometry(k,lam,seed):
    """Dense averaging only to produce independent test intertwiners E.

    Intertwiner spaces can have arbitrary complex gauges. Use all group
    elements of the small input in one BFS, independent of the SWAP.
    """
    n = sum(lam)
    target = complementary_actions(k,n)
    src = tuple(np.kron(young_generator(lam,i+1),s.conj())
                for i,s in enumerate(spin_lifts(gamma(n))))
    rng = np.random.default_rng(seed)
    shape = len(target[0]),len(src[0])
    z = rng.normal(size=shape)+1j*rng.normal(size=shape)
    total = np.zeros_like(z)
    words = [(tuple(range(n)),z)]
    seen = {words[0][0]}
    for perm,a in words:
        total += a
        for i,(t,u) in enumerate(zip(target,src,strict=True)):
            g = list(perm)
            g[i],g[i+1] = g[i+1],g[i]
            pair = tuple(g)
            if pair not in seen:
                seen.add(pair)
                words.append((pair,t @ a @ u.T.conj()))
    l,s,r = np.linalg.svd(total,full_matrices=False)
    if len(s)!=shape[1] or min(s)<1e-8:
        raise ValueError("insufficient projective multiplicity")
    return l @ r


def coupled_exterior(k,lam,isometry):
    """Feed the dual index to E, then swap the remaining explicit index."""
    n = sum(lam)
    d = 2**(n//2)
    source = spin_bell(n).reshape(d,d,d*d)
    e = isometry.reshape(len(isometry),len(tableaux(lam)),d)
    intermediate = np.einsum("hpb,abs->haps",e,source)
    return swap_factor(k,n) @ intermediate.reshape(len(isometry)*d,-1)


def signed_swap(n,i):
    """Ordinary exterior permutation matrix for an adjacent exchange."""
    u = np.zeros((1<<n,1<<n))
    for s in range(1<<n):
        x,z = (s>>i)&1,(s>>(i+1))&1
        new = s^((x^z)<<i)^((x^z)<<(i+1))
        u[new,s] = (-1)**(x*z)
    return u
