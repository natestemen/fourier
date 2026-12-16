"""Dense checks of the determinant closure of one or two marked boxes.

The one-marked input is evaluated by its vertical-strip formula and
the output by an independent four-factor recoupling. These are
validation matrices. Their polar decompositions are not fast circuits.
"""
from fractions import Fraction
from itertools import combinations
from math import comb, factorial, prod, sqrt

import numpy as np

if __package__:
    from . import square_recoupling as sr
else:
    import square_recoupling as sr


def _shape(x):
    """Decreasing shifted coordinates to partition."""
    return tuple(t for j, v in enumerate(x) if (t := v-len(x)+1+j))


def _coords(part, p):
    return tuple(v+p-1-j for j, v in enumerate(part+(0,)*(p-len(part))))


def _coefficient(p, count):
    t = count-1
    return sqrt(factorial(t)*factorial(t+1))*factorial(p-1-t)/(factorial(p-1)*factorial(p))


def additions(x, n, i):
    """Yield shifted targets, number of boxes, and normalized coefficients."""
    p = len(x)
    assert i == 0 or x[i-1] > x[i]+1
    dim_ratio = prod(Fraction(x[i]-v+1, x[i]-v) for j, v in enumerate(x) if j != i)
    for size in range(1, p+1):
        for group in combinations(range(p), size):
            if i not in group:
                continue
            y = tuple(v+int(j in group) for j, v in enumerate(x))
            if len(set(y)) != p:
                continue
            weight = prod(Fraction(x[i]-x[j]+1, x[i]-x[j]) for j in group if j != i)
            base = prod(v+1 if j in group else n+1-v for j, v in enumerate(x))
            yield y, size, _coefficient(p, size)*float(weight)*base/sqrt((x[i]+1)*dim_ratio)


def input_lift(r, p):
    """The lift from one marked pair to the auxiliary and larger rectangle."""
    n = p+r-1
    targets = tuple(t[::-1] for t in combinations(range(n+2), p))
    sources = tuple((t[::-1], i) for t in combinations(range(n+1), p)
                    for i in range(p) if i == 0 or t[p-i] > t[p-1-i]+1)
    rows = tuple((t, j) for t in targets for j in range(1, p+1))
    pos = {v:j for j, v in enumerate(rows)}
    mat = np.zeros((len(rows), len(sources)))
    for col, (x, i) in enumerate(sources):
        for y, k, val in additions(x, n, i):
            mat[pos[y, k], col] = val
    return rows, sources, mat


def one_marked(r, p):
    """Compare the two lifts in Young reference order, including absolute scales."""
    a = (r,)*p
    rho = (r+1,)+a[1:]
    e, s = (1,)*p, (1,)*(p-1)
    l = (r+1,)*p
    ins, outs, main = sr.kernel(rho, rho, a, a)
    aux_in, aux_out, aux = sr.kernel(s, s, e, e)
    big_in, big_out, big = sr.kernel(l, l, l, l)

    rows, sources, mat = input_lift(r,p)
    ii = [rows.index((_coords(x.kappa,p), 1+sum(y.kappa))) for x in big_in for y in aux_in]
    def source_of(x):
        z = _coords(x.omega,p)
        i, = (j for j,v in enumerate(_coords(x.kappa,p)) if v != z[j])
        return z, i
    jj = [sources.index(source_of(x)) for x in ins]
    f = mat[np.ix_(ii,jj)]
    g = np.zeros_like(f)
    seed = sr.Input(rho, a, s, e, 0,0,0,0)
    for col, t in enumerate(outs):
        for h, v in enumerate(big_out):
            for k, u in enumerate(aux_out):
                val = sum(sr.overlap(t.t, l, l, u.t, seed, sr.Output(v.t,0,j))**2
                          for j in range(len(sr.subduction(t.t,u.t,v.t))))
                g[h*len(aux_out)+k, col] = (val*sqrt(sr.density(v.t)/sr.density(t.t)/sr.density(u.t))
                                                    *float(prod(sr.density(a) for a in seed[:4])/sr.density(l)**2))
    return main, np.kron(big,aux), f, g


def polar_isometry(matrix):
    u, s, v = np.linalg.svd(matrix, full_matrices=False)
    if s[-1] <= 1e-12*s[0]:
        raise ValueError("rank deficient at double precision")
    return u @ v


def auxiliary_fields(z):
    """Diagonal matrix of column-auxiliary fields, rows indexed by t."""
    z = np.asarray(z)
    p = len(z)
    mat = np.zeros((p, p))
    for a in range(p):
        c = [1.]
        for j in range(p):
            if j != a:
                c = np.convolve(c, [1-z[j], z[j]])
        for t in range(p):
            mat[t, a] = (-1)**(p-1-t)*_coefficient(p, t+1)*sqrt(z[a])*c[t]
    return mat


def paired_fields(z):
    """Test coefficients on torus-allowed entries for both routings, omitting signs."""
    p = len(z)
    fields = auxiliary_fields(z), auxiliary_fields(1-np.asarray(z))
    entries = tuple((a,b,c,d) for a in range(p) for b in range(p)
                    for c,d in sorted({(a,b),(b,a)}))
    mat = np.zeros((2*p*p,len(entries)))
    for i, (a,b,c,d) in enumerate(entries):
        if (a,b) == (c,d):
            mat[:p*p,i] = np.kron(fields[0][:,a],fields[0][:,b])
        if (a,b) == (d,c):
            mat[p*p:,i] = np.kron(fields[1][:,a],fields[1][:,b])
    return mat


def residual_lift(r,p):
    """Raw partial-character isometry and normalized radial lift of §5."""
    n = r+p-1
    _, sources, _ = input_lift(r,p)
    rows = tuple((a,y[::-1]) for a in range(n+1)
                 for y in combinations(range(n+1), p-1))
    pos = {v:j for j,v in enumerate(rows)}
    raw = np.zeros((len(rows),len(sources)))
    radial = np.zeros_like(raw)
    for j,(x,i) in enumerate(sources):
        m = x[i]
        b = np.eye(n+1)
        for k in x:
            if k < m:
                b[k+1:m+1,k] -= 1/(m-k)
            if k > m+1:
                b[m+1:k+1,k] -= 1/(k-m)
        b = b[:, x[:i]+x[i+1:]]
        b /= np.linalg.norm(b,axis=0)
        for v in combinations(range(n+1),p-1):
            y = v[::-1]
            a = sum(x)-sum(y)
            if not 0 <= a <= n:
                continue
            val = (-1)**i*np.linalg.det(b[list(y),:])
            ix = pos[a,y]
            raw[ix,j] = val
            radial[ix,j] = (val * sqrt((a+1)/(m+1)) * prod(comb(n,k) for k in x)
                            / comb(n,a)/prod(comb(n,k) for k in y))
    return rows, sources, raw, radial


def _phi(n, k, z):
    return (-1)**(n-k)*z**k*(1-z)**(n-k)/(factorial(k)*factorial(n-k))


def compare_residue(r,p,z):
    """Contract (8) with every auxiliary and compare with (4) as radial functions."""
    z = np.asarray(z)
    n = r+p-1
    labels, sources, f = input_lift(r,p)
    target = np.array([np.linalg.det([_phi(n+1,v,z) for v in x])*np.eye(p)[j-1]
                       for x,j in labels]).T @ f
    rows, cols, _, s = residual_lift(r,p)
    assert sources == cols
    def term(a,y,j):
        rest = np.delete(z,j)
        alt = np.linalg.det([_phi(n,k,rest) for k in y]) if y else 1.
        return (-1)**(j+p*(p-1)//2)*alt*_phi(n,a,z[j])*sqrt(z[j]/(a+1))
    fields = np.array([[term(a,y,j) for a,y in rows] for j in range(p)]) @ s
    # The original splitting has a p from normalized marked lines. It cancels
    # the 1/p in the contraction. Both scalar alternants are in decreasing order.
    projected = auxiliary_fields(z) @ fields
    target *= (-1)**(p*(p-1)//2)
    return np.linalg.norm(projected-target)/np.linalg.norm(target)
