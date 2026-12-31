"""Large first-row transitions in the signed product generator."""
from math import comb, exp, factorial, log1p, prod, sqrt

from . import merge_determinant as md, merge_product as mp


def large_pair(d, m):
    k = 4*d*d
    if d*d-m < d or m < 1:
        raise ValueError("Need an overhang of at least m boxes.")
    tail = (d,)*(2*d)
    return k, (k//2,)+tail, (k//4,)+tail, (k//4-m,)+tail


def growing_entry(d, m, s):
    """Signed generator entry. Compute the short Gram ratio before exponentiating."""
    k, alpha, nu, lam = large_pair(d, m)
    j = k//4
    h = j+m
    p = k/s**2
    x = mp.cells(nu, lam)

    def c(z, shape):
        return prod((z+i)/(z+i-r) for i, r in enumerate(shape, 1))

    # Each of the two marked strips has consecutive first-row contents.
    strip_log = sum(log1p(m/(p+j-y)) for y in mp.cells(alpha, nu))
    ratio = sqrt(c(p+j, nu)/c(p+h, lam))*exp(strip_log)
    ratio *= prod(p+h-y for y in x)/sqrt(mp.falling(p-j, m)*mp.falling(p+h, m))
    deletion = comb(h, m)*sqrt(md.dimension(lam)/md.dimension(nu))
    norm = sqrt(mp.falling(k-j, m)*mp.falling(p-j, m)/(k*p)**m)
    den = prod((1+(h-y)/p)*(1+(j+1-y)/p) for y in x)
    return (-1)**m*factorial(m-1)*(s**3/k)**(m-1)*deletion*norm*ratio/den
