"""One-pair marked outgoing lift via a small-rank polynomial flag.

These are dense references. No crossed matrix is used in the QR construction.
The direct comparison in compare_young() is limited to small letter counts.
"""
from math import comb, factorial, prod, sqrt

import numpy as np

if __package__:
    from .box_closure import residual_lift
    from .hahn_circuit import Lattice, exterior, hahn_matrix
    from .square_recoupling import kernel
else:
    from box_closure import residual_lift
    from hahn_circuit import Lattice, exterior, hahn_matrix
    from square_recoupling import kernel


def _moment(n,t):
    """Coefficients of z^x in orthonormal Jacobi polynomials for z^t dz."""
    f = factorial
    return np.array([[0. if j>x else sqrt(2*j+1+t)*f(x)*f(x+t)/
                      (f(x-j)*f(x+j+t+1)) for x in range(n+1)]
                     for j in range(n+1)])


def _factor(n,a,y):
    return 1/sqrt((n+2+a)*prod(factorial(n+1+j)*factorial(n-j) for j in (a,)+y))


def _lead(a,y):
    return (sqrt(2*a+2)*comb(2*a+1,a)/4**a *
            prod(sqrt(2*j+1)*comb(2*j,j)/4**j for j in y))


def _qr(a):
    q,r = np.linalg.qr(a)
    return q*np.sign(np.diag(r))


def _basis(p,r):
    rows,sources,j,s = residual_lift(r,p)
    cols = [(x,x[k]) for x,k in sources]
    order = sorted(range(len(cols)),key=lambda i:(sum(cols[i][0]),*cols[i]))
    return rows,[cols[i] for i in order],j[:,order],s[:,order]


def haar_flag(p,r):
    """Return Jacobi rows, ordered sources, Helmert lift and Haar lift."""
    n = p+r-1
    rows,cols,j,_ = _basis(p,r)
    a = np.kron(_moment(n,1),exterior(_moment(n,0),p-1)) @ j
    return rows,cols,j,_qr(a)


def collision(p,r):
    """Test coincidence of the distinguished and any unmarked coordinate."""
    from itertools import combinations
    from scipy.special import eval_jacobi
    n = p+r-1
    if p==1:
        return np.zeros((0,n+1))
    rows = _basis(p,r)[0]
    y_index = {u[::-1]:k for k,u in enumerate(combinations(range(n+1),p-2))}
    size = 2*n+1
    z = np.cos(np.pi*(np.arange(size)+.5)/size)
    c = np.zeros((len(y_index)*size,len(rows)))
    for i,(a,y) in enumerate(rows):
        marked = sqrt(2*a+2)*eval_jacobi(a,0,1,z)
        for k,b in enumerate(y):
            j = y_index[y[:k]+y[k+1:]]*size
            c[j:j+size,i] = (-1)**k*marked*sqrt(2*b+1)*eval_jacobi(b,0,0,z)
    return c


def reverse_flag(p,r):
    """Use the coincidence projector and reverse QR, avoiding the power basis."""
    from scipy.linalg import null_space
    rows,cols,j,_ = _basis(p,r)
    c = collision(p,r)
    image = null_space(c) if p>1 else np.eye(len(rows))
    assert image.shape[1] == len(cols)
    e = j*np.array([_lead(a,y) for a,y in rows])[:,None]
    pe = image @ (image.T @ e)
    return rows,cols,j,_qr(pe[:,::-1])[:,::-1]


def outgoing(p,r,*,reverse=False):
    """Physical outgoing lift with the spectator degrees taken in decreasing order."""
    n = p+r-1
    rows,cols,_,q = (reverse_flag if reverse else haar_flag)(p,r)
    a = np.array([_factor(n,m,tuple(i for i in x if i!=m)) for x,m in cols])
    b = np.array([_factor(n,m,y) for m,y in rows])
    return rows,cols,(-1)**(p*(p-1)//2)*q*a[None,:]/b[:,None]


def compare_young(p,r,*,reverse=False):
    """Full signed relation U S_F = S_G K in matching Jacobi degree order."""
    n = p+r-1
    a = (r,)*p
    rho = (r+1,)+a[1:]
    ins,outs,k = kernel(rho,rho,a,a)
    rows,cols,_,sf = _basis(p,r)
    _,_,sg = outgoing(p,r,reverse=reverse)
    h = hahn_matrix(Lattice(n,n,n,n))[::-1,:]
    m = hahn_matrix(Lattice(n+1,n+1,n,n))[::-1,:]
    u = np.kron(m,exterior(h,p-1))

    def coord(z):
        return tuple(x+p-i-1 for i,x in enumerate(z+(0,)*(p-len(z))))

    def source(z):
        x = coord(z.omega)
        i = next(i for i,(a,b) in enumerate(zip(x,coord(z.kappa))) if a!=b)
        return cols.index((x,x[i]))

    def target(z):
        lam = tuple(r-x for x in reversed(z.t[p:]+(0,)*(2*p-len(z.t))))
        i = next(i for i,(x,y) in enumerate(zip(lam,z.t)) if x+r!=y)
        return cols.index((coord(lam),coord(lam)[i]))

    assert len(cols)==len(ins)==len(outs)
    lhs = u @ sf[:,[source(x) for x in ins]]
    rhs = sg[:,[target(x) for x in outs]] @ k
    return np.linalg.norm(lhs-rhs)
