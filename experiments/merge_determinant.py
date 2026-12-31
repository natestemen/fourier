"""Fused signed-flow entries for p >= k. Cancellations use rational arithmetic."""
from collections import Counter
from fractions import Fraction
from itertools import combinations, product
from math import factorial, gcd, lcm, prod, sqrt


def shifted(lam, d):
    return tuple(v-i for i, v in enumerate(lam+(0,)*(d-len(lam)), 1))


def pair(x, y):
    """Cancel factorials before forming large products."""
    counts = Counter()
    for u in x:
        for v in y:
            if u >= v:
                counts[u-v] += 1
            else:
                counts[v-u-1] -= 1
    return Fraction(prod(factorial(q)**c for q, c in counts.items() if c > 0),
                    prod(factorial(q)**(-c) for q, c in counts.items() if c < 0))


def vand(x):
    return prod(u-v for u, v in combinations(x, 2))


def dimension(lam):
    d = len(lam)
    x = shifted(lam, d)
    return factorial(sum(lam))*vand(x)//prod(factorial(u+d) for u in x)


def fall(k, h):
    return factorial(k)//factorial(k-h)


def gram_sq(lam, alpha, beta, p=None):
    k = sum(alpha)
    p = k if p is None else p
    n = sum(lam)
    h = k-n
    z = p+h
    c = prod(Fraction(z+i, z+i-r) for i, r in enumerate(lam, 1))
    def centered(shape):
        return prod(z+i-j for i, r in enumerate(shape, 1)
                    for j in range(1+(lam[i-1] if i <= len(lam) else 0), r+1))
    return Fraction(fall(p, h)*fall(z, h), centered(alpha)*centered(beta))*c


def channels(alpha, beta):
    """All legal hidden diagrams, only needed by the small reference checks."""
    d = max(len(alpha), len(beta))
    a = alpha+(0,)*(d+1-len(alpha))
    b = beta+(0,)*(d+1-len(beta))
    rows = [range(max(a[i+1], b[i+1]), min(a[i], b[i])+1) for i in range(d)]
    return [tuple(r for r in v if r) for v in product(*rows)]


def determinant(matrix):
    """Factor out row content and use fraction-free Bareiss elimination."""
    n = len(matrix)
    m = []
    scale = Fraction(1)
    for row in matrix:
        den = lcm(*(v.denominator for v in row))
        values = [v.numerator*(den//v.denominator) for v in row]
        common = gcd(*values)
        if not common:
            return Fraction(0)
        scale *= Fraction(common, den)
        m.append([v//common for v in values])
    last = 1
    for j in range(n):
        idx = next((i for i in range(j, n) if m[i][j]), None)
        if idx is None:
            return Fraction(0)
        if idx != j:
            m[j], m[idx] = m[idx], m[j]
            scale = -scale
        pivot = m[j][j]
        for i in range(j+1, n):
            for t in range(j+1, n):
                m[i][t] = (pivot*m[i][t]-m[i][j]*m[j][t])//last
        last = pivot
    return scale*last


def moment_determinant(rows):
    """Absorb singleton rows into the Vandermonde before elimination."""
    fixed = [row[0][0] for row in rows if len(row) == 1]
    scale = vand(fixed)*prod(row[0][1] for row in rows if len(row) == 1)
    size = len(rows)-len(fixed)
    matrix = []
    for row in rows:
        if len(row) == 1:
            continue
        moments = [Fraction(0)]*size
        for x, weight in row:
            coeff = weight*prod(abs(x-y) for y in fixed)
            for j in range(size):
                moments[j] += coeff*x**(size-j-1)
        matrix.append(moments)
    return scale*determinant(matrix)


def entry_parts(lam, nu, alpha, beta, p=None):
    """Return (determinant, squared prefactor) for row nu and column lam."""
    d = max(len(alpha), len(beta))
    a, b, l, v = (shifted(r, d) for r in (alpha, beta, lam, nu))
    k = sum(alpha)
    p = k if p is None else p
    h, r = k-sum(lam), k-sum(nu)
    z = p+h
    rows = []
    for i in range(d):
        row = []
        for x in range(max(l[i], v[i]), min(a[i], b[i])+1):
            coeff = Fraction((-1)**(x-v[i])*factorial(x+d),
                             prod(z-c for c in range(l[i]+1, x+1)))
            coeff /= pair((x,), l+v)*pair(a+b, (x,))
            row.append((x, coeff))
        rows.append(row)
    pref_sq = Fraction(dimension(lam)*dimension(nu), factorial(sum(lam))**2)
    pref_sq *= pair(a+b, l+v)/gram_sq(lam, alpha, beta, p)
    pref_sq *= Fraction(factorial(p-r)*factorial(k-h), factorial(p-h)*factorial(k-r))
    return moment_determinant(rows), pref_sq


def entry(lam, nu, alpha, beta, p=None):
    det, pref = entry_parts(lam, nu, alpha, beta, p)
    return (-1 if det < 0 else 1)*sqrt(det*det*pref)


def opposite_parts(lam, nu, alpha, beta, p=None):
    """Use the opposite triangular expansion, summing subshapes of both endpoints."""
    k = sum(alpha)
    p = k if p is None else p
    h, r = k-sum(lam), k-sum(nu)
    d = max(len(alpha), len(beta))
    a, b, l, v = (shifted(rho, d) for rho in (alpha, beta, lam, nu))
    rows = []
    for i in range(d):
        row = []
        low = max(a[i+1], b[i+1])+1 if i+1 < d else -d
        for x in range(low, min(l[i], v[i])+1):
            coeff = Fraction((-1)**(l[i]-x),
                             factorial(x+d)*prod(p+h+1-c for c in range(x+1, l[i]+1)))
            coeff *= pair(a+b, (x,))/pair(l+v, (x,))
            row.append((x, coeff))
        rows.append(row)
    pref_sq = Fraction(factorial(k-h)*factorial(k-r)*factorial(p-h),
                       factorial(p-r)*dimension(lam)*dimension(nu))
    pref_sq *= gram_sq(lam, alpha, beta, p)*(vand(l)*vand(v))**2/pair(a+b, l+v)
    return moment_determinant(rows), pref_sq
