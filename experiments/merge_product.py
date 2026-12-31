"""The body-frame connection of the signed determinant on compact channels."""
from fractions import Fraction
from itertools import product
from math import factorial, prod, sqrt

import numpy as np

from . import merge_determinant as md


def falling(v, m):
    return prod(v-i for i in range(m))


def cells(mu, lam):
    """Contents in mu/lam for nested shapes."""
    return tuple(j-i for i, end in enumerate(mu, 1)
                 for j in range((lam[i-1] if i <= len(lam) else 0)+1, end+1))


def nested(lam, mu):
    return len(lam) <= len(mu) and all(x <= y for x, y in zip(lam, mu))


def split(gamma, mu, lam):
    return prod(1+Fraction(1, y-x) for y in cells(gamma, mu) for x in cells(mu, lam))


def deletion(mu, lam, a, b):
    if not nested(lam, mu):
        return 0.
    return sqrt(Fraction(md.dimension(lam), md.dimension(mu))
                *split(a, mu, lam)*split(b, mu, lam))


def gram(lam, a, b, p):
    h = sum(a)-sum(lam)
    z = p+h
    c = prod((z+1-x)/(z-x) for x in cells(lam, ()))
    g = prod(z-x for gamma in [a, b] for x in cells(gamma, lam))
    return sqrt(falling(p, h)*falling(z, h)*c/g)


def deformation(cells_x, t):
    """Alternating shifted denominator sum after clearing the common denominator."""
    x = tuple(cells_x)
    m = len(x)
    total = 0
    for subset in product((0, 1), repeat=m):
        weight = prod(1+Fraction(1, xi-xj)
                      for i, xi in enumerate(x) if subset[i]
                      for j, xj in enumerate(x) if not subset[j])
        total += weight*prod(xi-m+1 if keep else -xi-t
                             for xi, keep in zip(x, subset, strict=True))
    return total


def connection(a, b, p):
    """U^T dU/dp via a single strip product per comparable pair."""
    k = sum(a)
    labels = md.channels(a, b)
    result = np.zeros((len(labels),)*2)
    for i, lam in enumerate(labels):
        h = k-sum(lam)
        for l, mu in enumerate(labels):
            j = k-sum(mu)
            m = h-j
            if m < 1 or not nested(lam, mu):
                continue
            denom = prod((p+h-c)*(p+j+1-c) for c in cells(mu, lam))
            result[i, l] = ((-1)**(m+1)*factorial(m-1)
                            *sqrt(falling(k-j, m)*falling(p-j, m))
                            *deletion(mu, lam, a, b)
                            *gram(mu, a, b, p)/gram(lam, a, b, p)/(2*denom))
    return result-result.T


def from_incidence(a, b, p):
    """Direct QR and its logarithmic derivative in compact coordinates."""
    k = sum(a)
    labels = md.channels(a, b)
    z = np.zeros((len(labels),)*2)
    d = []
    for i, mu in enumerate(labels):
        j = k-sum(mu)
        d.append(.5*sum(1/(p-x) for x in range(j)))
        for l, lam in enumerate(labels):
            m = sum(mu)-sum(lam)
            if nested(lam, mu):
                z[i, l] = (sqrt(falling(k-j, m)/falling(p-j, m))
                           *deletion(mu, lam, a, b))
    order = np.argsort(list(map(sum, labels)), kind="stable")
    u, r = np.linalg.qr(z[:, order])
    u = (u*np.sign(np.diag(r)))[:, np.argsort(order)]
    sizes = np.array(list(map(sum, labels)))
    return u, (u.T @ np.diag(d) @ u)*np.sign(sizes[:, None]-sizes)


def transfer(a, b, s):
    """dU/ds in the rotating frame via (10)-(12) on single deletions."""
    k = sum(a)
    labels = md.channels(a, b)
    result = np.zeros((len(labels),)*2)
    steps = []
    for i, lam in enumerate(labels):
        for v, nu in enumerate(labels):
            j = k-sum(nu)
            if sum(nu)-sum(lam) != 1 or not nested(lam, nu):
                continue
            r = s*s/k
            def logterm(x, t):
                return np.log1p(r/(1+r*(t-x)))
            hh = (-np.log1p(r*(j+1))
                  + sum(logterm(y, j)-logterm(y, j+1) for y in cells(nu, ()))
                  + sum(logterm(y, j) for g in (a,b) for y in cells(g, nu)))/2
            x, = cells(nu, lam)
            d = (x-j)/k
            first = 1+s*s*(1/k-d)
            coeff = (sqrt((k-j)/k)*deletion(nu, lam, a, b)
                     *np.exp(hh)*sqrt(1+r/first))
            steps.append((i, v, first, coeff))
    for m in range(1, min(a[0], b[0])+1):
        op = np.eye(len(labels))
        for u in range(m):
            mat = np.zeros_like(result)
            for i, v, first, coeff in steps:
                if k-sum(labels[v]) >= u:
                    mat[i,v] = coeff*first/((first-u*r)*(first+(m-u-1)*r))
            op = mat @ op
        result += (-1)**m*(s**3/k)**(m-1)/m*op
    return result-result.T
