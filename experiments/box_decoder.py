"""Two-box rectangular predecessor and copy decoder, without large LR matrices.

The small Gram matrix is in the positive off-diagonal Young convention.
Only young_gram() builds skew representation matrices, for cross-checks.
"""
from math import prod, sqrt
from fractions import Fraction

import numpy as np

if __package__:
    from .box_channels import margin, paths
else:
    from box_channels import margin, paths


def labels(p,r,t):
    """Return (rectangular predecessor, paths in physical row indices)."""
    orders = paths(p,r,t)
    if not orders:
        raise ValueError("not a channel")
    z = list(t)+(2*p-len(t))*[0]
    if z[p]>r:
        orders = ((p-1,p),)
    for i in orders[0]:
        z[i] -= 1
    return tuple(x for x in z if x), orders


def gram(p,r,t):
    """Compression of P(Ax=rho) P(By=rho) to the predecessor path space."""
    nu, orders = labels(p,r,t)
    base = nu+(0,)*(2*p-len(nu))
    l = p+r
    c = [(base[i]-i,base[j]-j+int(i==j)) for i,j in orders]
    d = [x-r+p for x,_ in c]
    denominator = sum(c[0])-2*(r-p)
    swap = np.diag([1/(y-x) for x,y in c])
    if len(d)==2:
        swap[0,1] = swap[1,0] = sqrt(1-swap[0,0]**2)
    a = np.diag([x/l for x in d])
    eye = np.eye(len(d))
    return ((eye+a) @ (eye+swap @ a @ swap)
            - (eye-a @ a) @ swap/denominator)/4


def _ratio(z,i):
    """Delta(new)/Delta(old) after adding a box in row i, with fixed padding."""
    x = [a+len(z)-1-j for j,a in enumerate(z)]
    return prod((Fraction(x[i]+1-v,x[i]-v) for j,v in enumerate(x) if i!=j),
                start=Fraction(1,x[i]+1))


def scale2(p,r,t):
    nu,orders = labels(p,r,t)
    z = list(nu)+[0]*(2*p-len(nu))
    f = Fraction(p+r,p)**2
    for i in orders[0]:
        f *= _ratio(z,i)
        z[i] += 1
    return f


def two_copy_success(p,r,t):
    """Uncorrected two-copy singular values, before uniform equalization."""
    eigenvalues = np.linalg.eigvalsh(gram(p,r,t))
    return float(scale2(p,r,t))*np.sqrt(np.outer(eigenvalues,eigenvalues))


def young_overlap(p,r,t):
    """Independent restriction using explicit Specht maps for small inputs."""
    if __package__:
        from . import square_recoupling as sr
    else:
        import square_recoupling as sr
    a = (r,)*p
    rho = margin(p,r)
    nu,orders = labels(p,r,t)
    n = p*r
    # Order A B x y. Fix the same first tableau in each of A and B.
    basis = sr.words(a,t)
    pos = {w:i for i,w in enumerate(basis)}
    v = np.zeros((len(basis),len(orders)))
    for k,order in enumerate(orders):
        for w,amp in zip(sr.words(a,nu),sr.subduction(a,a,nu)[0][:,0],strict=True):
            v[pos[w+tuple(i+1 for i in order)],k] = amp
    # Order A x B y, then interchange x and B on the skew suffix.
    m = sr.subduction(rho,rho,t)
    u = np.zeros((len(basis),len(m)))
    for j,q in enumerate(m):
        idx = sr.words((),rho).index(sr.words((),a)[0]+(1,))
        for w,amp in zip(sr.words(rho,t),q[:,idx],strict=True):
            u[pos[(1,)+w],j] = amp
    overlap = v.T @ sr.action(a,t,(n,)+tuple(range(n))+(n+1,)) @ u
    return overlap


def young_gram(p,r,t):
    overlap = young_overlap(p,r,t)
    return overlap @ overlap.T


def gt_count(intervals):
    """Exact count of GT completions for a possibly clipped next row.

    Intervals are on strictly decreasing shifted coordinates, endpoint inclusive.
    Columns are the binomial polynomial basis, ordered by decreasing degree.
    """
    from math import comb
    n = len(intervals)
    if any(b<a for a,b in intervals):
        return 0
    if not n:
        return 1
    z = [[comb(b+1,k)-comb(a,k) for k in range(n,0,-1)] for a,b in intervals]
    old = 1
    for k in range(n-1):
        pivot = z[k][k]
        for i in range(k+1,n):
            for j in range(k+1,n):
                q,rem = divmod(pivot*z[i][j]-z[i][k]*z[k][j],old)
                assert not rem
                z[i][j] = q
        old = pivot
    return z[-1][-1]


def equalized(p,r,t,*,cap=None):
    """Successful single-copy matrix in its polar gauge, and Grover count."""
    f = float(scale2(p,r,t))
    g = gram(p,r,t)
    w,v = np.linalg.eigh(f*g/len(g))
    a = (v*np.sqrt(w)) @ v.T
    steps = 32*(cap or p)**2
    amplitude = np.sin(np.pi/(4*steps+2))
    attenuation = (v*(amplitude/np.sqrt(w))) @ v.T
    return a @ attenuation, attenuation, steps
