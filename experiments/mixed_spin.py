"""Dense homogeneous spin checks and fixed pads for unrestricted couplings.

The projective generators use a redundant Clifford axis at every
label, including diagonal labels with vanishing JM eigenvalue.
The tiny intertwiners use group averaging only for verification.
"""
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from math import factorial, isqrt, prod, sqrt

import numpy as np

if __package__:
    from .spin_phase import gamma, spin_lifts, spin_bell, signed_swap, staircase
    from .streaming_induction import tableaux, young_generator
else:
    from spin_phase import gamma, spin_lifts, spin_bell, signed_swap, staircase
    from streaming_induction import tableaux, young_generator


def double_staircase(p,q):
    return tuple(p+q-1-2*i for i in range(min(p,q)))


def spin_envelopes(n):
    """Even-size ordinary and strict pads for the two unrestricted couplings."""
    if type(n) is not int or n < 2 or n % 2:
        raise ValueError("positive even prefix required")
    rows = (isqrt(8*n+1)-1)//2
    ordinary = [n//i for i in range(1, n+1)]
    shifted = [(n-i*(i-1)//2)//i for i in range(1, rows+1)]
    for envelope in (ordinary, shifted):
        envelope[0] += sum(envelope) % 2
    return tuple(ordinary), tuple(shifted)


def shifted_dimension(shape):
    f = Fraction(factorial(sum(shape)),prod(factorial(x) for x in shape))
    f *= prod(Fraction(x-y,x+y) for x,y in combinations(shape,2))
    assert f.denominator == 1
    return f.numerator


def ordinary_dimension(shape):
    return factorial(sum(shape))//prod(
        w-j+sum(z>j for z in shape[i+1:])
        for i,w in enumerate(shape) for j in range(w)
    )


@lru_cache(maxsize=None)
def shifted_words(shape):
    """Coordinates in entry order, both row and column zero based."""
    if not shape:
        return ((),)
    out = []
    for i,w in enumerate(shape):
        if i+1 < len(shape) and w <= shape[i+1]+1:
            continue
        lower = shape[:i]+((w-1,) if w>1 else ())+shape[i+1:]
        out.extend(t+((i,i+w-1),) for t in shifted_words(lower))
    return tuple(out)


def shifted_content(t,i):
    return t[i][1]-t[i][0]


def pair_scalars(x,y):
    q,r = x*(x+1)//2,y*(y+1)//2
    if q == r:
        raise ValueError("adjacent entries have equal shifted content")
    a = 1/((sqrt(r)-sqrt(q))*sqrt(2))
    b = 1/((sqrt(r)+sqrt(q))*sqrt(2))
    c = sqrt(max(0,1-(r+q)/(r-q)**2))
    return a,b,c


@lru_cache(maxsize=None)
def shifted_ops(shape):
    n = sum(shape)
    assert n%2 == 0
    tabs = shifted_words(shape)
    d = 2**(n//2)
    axes = gamma(n)
    ops = []
    for i in range(n-1):
        op = np.zeros((len(tabs),d,len(tabs),d),dtype=complex)
        v = (axes[i+1]-axes[i])/sqrt(2)
        w = (axes[i+1]+axes[i])/sqrt(2)
        for j,t in enumerate(tabs):
            x,y = [shifted_content(t,k) for k in (i,i+1)]
            a,b,c = pair_scalars(x,y)
            op[j,:,j,:] = a*v+b*w
            if c:
                s = t[:i]+(t[i+1],t[i])+t[i+2:]
                op[tabs.index(s),:,j,:] = v*c
        ops.append(op.reshape(len(tabs)*d,-1))
    return tuple(ops)


def jm_ops(shape):
    """Independent shifted contents for all n labels."""
    tabs = shifted_words(shape)
    axes = gamma(sum(shape))
    for j,axis in enumerate(axes):
        c = [shifted_content(t,j) for t in tabs]
        yield np.kron(np.diag([sqrt(x*(x+1)/2) for x in c]),axis)


def pair_rotor(shape,i):
    """Local even Clifford rotation mapping the fixed v_i to shifted t_i."""
    tabs = shifted_words(shape)
    n = sum(shape)
    d = 2**(n//2)
    axes = gamma(n)
    v,w = (axes[i+1]-axes[i])/sqrt(2),(axes[i+1]+axes[i])/sqrt(2)
    out = np.zeros((len(tabs),d,len(tabs),d),dtype=complex)
    for j,t in enumerate(tabs):
        x,y = [shifted_content(t,k) for k in (i,i+1)]
        a,b,c = pair_scalars(x,y)
        h = sqrt(1-b*b)
        # Reflections about a tilted axis.  hZ is rotated into aZ+cX.
        if c and x>y:
            continue
        rows = [j] if not c else [j,tabs.index(t[:i]+(t[i+1],t[i])+t[i+2:])]
        if c:
            cosine,sine = sqrt((1+a/h)/2),sqrt(max(0,1-a/h)/2)
            rot = np.array([[cosine,-sine],[sine,cosine]])
        else:
            rot = np.ones((1,1))
        for z,col in enumerate(rows):
            hsign = (1-2*z)*h if c else a
            spin = sqrt((1+hsign)/2)*np.eye(d)+sqrt(max(0,(1-hsign)/2))*(w @ v)
            for dst,row in enumerate(rows):
                out[row,:,col,:] = rot[dst,z]*spin
    return out.reshape(len(tabs)*d,-1)


def spin_generators(n):
    return spin_lifts(gamma(n))


def mixed_source(shape):
    return tuple(np.kron(young_generator(shape,i+1),s.conj())
                 for i,s in enumerate(spin_generators(sum(shape))))


def staircase_source(k):
    delta = staircase(k)
    return tuple(np.kron(s,b) for s,b in
                 zip(spin_generators(sum(delta)),shifted_ops(delta),strict=True))


def ordinary_copies(shape,mult):
    return tuple(np.kron(young_generator(shape,i),np.eye(mult)) for i in range(1,sum(shape)))


def intertwiner(source,target,seed=5):
    """Small square homogeneous arrow by subgroup Reynolds projections."""
    rng = np.random.default_rng(seed)
    m = len(target[0])
    assert len(source[0]) == m
    w = rng.normal(size=(m,m))+1j*rng.normal(size=(m,m))
    for j in range(len(source)):
        # average S_{j+2}/S_{j+1} using descending products
        z = w
        for i in range(j,-1,-1):
            w = target[i] @ w @ source[i].T.conj()
            z = z+w
        w = z/(j+2)
    u,s,v = np.linalg.svd(w)
    assert s.min() > 1e-8
    return u @ v


def pad_shifted(small,large):
    """Place small tableaux in larger ones by a row-order suffix."""
    m,n = sum(small),sum(large)
    assert m%2 == n%2 == 0
    tail = tuple((i,i+j) for i,w in enumerate(large)
                 for j in range(small[i] if i<len(small) else 0,w))
    src,dst = shifted_words(small),shifted_words(large)
    rows = [dst.index(t+tail) for t in src]
    return np.kron(np.eye(len(dst))[:,rows],np.eye(2**(n//2))[:,::2**((n-m)//2)])


def pad_spin(n,m):
    """Undo the tail parity of the all-zero suffix of an even Clifford lift."""
    assert n%2 == m%2 == 0 and n <= m
    # spin_phase uses parity i^(m/2) γ_all = (-1)^(m/2) Z...Z
    suffix = int(((m-n)//2)%2)
    return np.eye(2**(m//2))[:,::2**((m-n)//2)] if not suffix else \
           np.eye(2**(m//2))[:,1::2**((m-n)//2)]


def full_bridge(p,q,k):
    """Actual exterior extractor for a small rectangle via two full homogeneous maps."""
    m = p*q
    R = (q,)*p
    beta = double_staircase(p,q)
    delta = staircase(k)
    n = sum(delta)
    left = intertwiner(mixed_source(R),shifted_ops(beta))
    right = intertwiner(staircase_source(k),ordinary_copies(delta,2**k))
    d = 2**(m//2)
    bell = spin_bell(m).reshape(d,d,d*d)
    middle = (pad_shifted(beta,delta) @ left).reshape(-1,len(tableaux(R)),d)
    state = np.einsum("ux,vpy,xyl->uvpl",pad_spin(m,n),middle,bell)
    return right @ state.reshape(len(right),-1)


def dispersed_staircase(k,b,shifted=False):
    """Antidiagonal schedule for ordinary Δ_k or shifted odd staircase."""
    step = 16*b*b
    cap = 4*b*step
    cells = []
    start = 0
    for level in range(2,2*k+1 if shifted else k+2):
        size = level//2 if shifted else level-1
        if size < cap:
            start += size
        order = sorted(range(size),key=lambda x:(x%step,x))
        cells.extend((r,level-2-r) for r in order)
    return start,cells


def packet(xs,shifted):
    """True and bare generator matrices on every order of a separated packet."""
    from itertools import permutations
    b = len(xs)
    orders = list(permutations(xs))
    axes = gamma(b) if shifted else None
    d = 2**(b//2) if shifted else 1
    full,bare = [],[]
    for i in range(b-1):
        actual = np.zeros((len(orders),d,len(orders),d),dtype=complex)
        ideal = np.zeros_like(actual)
        for z,w in enumerate(orders):
            x,y = w[i:i+2]
            target = orders.index(w[:i]+(y,x)+w[i+2:])
            if shifted:
                v = (axes[i+1]-axes[i])/sqrt(2)
                a,s,c = pair_scalars(x,y)
                diag = a*v+s*(axes[i+1]+axes[i])/sqrt(2)
            else:
                v = np.eye(1)
                diag = 1/(y-x)
                c = sqrt(1-diag*diag)
            actual[z,:,z,:] = diag
            actual[target,:,z,:] = c*v
            ideal[target,:,z,:] = v
        full.append(actual.reshape(len(orders)*d,-1))
        bare.append(ideal.reshape(len(orders)*d,-1))
    return full,bare


def relative_polar(full,bare):
    z = np.eye(len(full[0]),dtype=complex)
    for j in range(len(full)):
        acc = z
        for i in range(j,-1,-1):
            z = full[i] @ z @ bare[i].T.conj()
            acc = acc+z
        z = acc/(j+2)
    u,s,v = np.linalg.svd(z)
    return z,s,u @ v
