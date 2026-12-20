"""Exact real-parameter check of the 3x3 Clifford products in two-row-converter §2.

Exponents are in half-units on the positive factors a,b,k,n,D−2,...,D+2.
Clear common monomial denominators within each square-root class. A remaining
polynomial is zero if its values on a grid exceeding both degree bounds vanish.
"""
from collections import defaultdict

import numpy as np


class Term(dict):
    """Clifford mask and a tuple of integer exponents mapped to an integer."""

    def __neg__(self):
        return Term({word: -v for word, v in self.items()})

    def __add__(self, other):
        out = Term(self)
        for word, v in other.items():
            out[word] = out.get(word, 0)+v
        return out

    def __sub__(self, other):
        return self + -other

    def __mul__(self, other):
        out = Term()
        for (i, x), a in self.items():
            for (j, y), b in other.items():
                key = i ^ j, tuple(u+v for u, v in zip(x, y, strict=True))
                swaps = sum((j % h).bit_count() for h in (1, 2, 4) if h & i)
                out[key] = out.get(key, 0)+a*b*(-1)**swaps
        return out

    def __pow__(self, power):
        ((i, x), a), = self.items()
        assert not i and a == 1
        return Term({(0, tuple(power*u for u in x)): 1})

    def check_zero(self):
        classes = defaultdict(list)
        for (mask, x), v in self.items():
            if v:
                classes[mask, tuple(c % 2 for c in x)].append((x, v))
        for terms in classes.values():
            minimum = tuple(map(min, zip(*(x for x, v in terms))))
            poly = [(tuple((u-v)//2 for u, v in zip(x, minimum, strict=True)), c)
                    for x, c in terms]
            degree = max(sum(x) for x, c in poly)
            for b in range(1, degree+2):
                for d in range(3, degree+4):
                    bases = (b+d, b, 2*b+d, 2*b+d+1, *range(d-2, d+3))
                    assert sum(c*product(bases, x) for x, c in poly) == 0


def product(bases, exponents):
    value = 1
    for base, e in zip(bases, exponents, strict=True):
        value *= base**e
    return value


def test_formal_block_products():
    zero = Term()
    one, x, y, z = [Term({(mask, (0,)*9): 1}) for mask in (0, 1, 2, 4)]
    ar, br, kr, nr, m2, m1, dr, p1, p2 = [
        Term({(0, tuple(int(j == i) for j in range(9))): 1}) for i in range(9)]
    a, b, d = ar**2, br**2, dr**2
    h = ar*br*kr**-1
    g = m1*p1*dr**-2
    gm, gp = m2*dr*m1**-2, dr*p2*p1**-2
    c = kr*nr**-1*g
    l = x*kr**-1*(z+(one+one)*ar*br*nr**-1*dr**-2*y)
    x0, x1 = (kr*x-z)*nr**-1, (kr*x+z)*nr**-1
    z0, z1 = (kr*z+x)*nr**-1, (kr*z-x)*nr**-1
    q0 = a*kr**-1*x0-h*y
    q2 = -b*kr**-1*x1+h*y
    q11 = (b-one)*kr**-1*x0 + p2**2*dr**-2*h*y
    q22 = -(a-one)*kr**-1*x1 - m2**2*dr**-2*h*y
    q12 = kr*g*x
    hp = h*y-b*nr**-1*kr**-1*z
    hm = h*y+a*nr**-1*kr**-1*z
    # Equation (3) for all three input sectors.
    top, bottom = a*nr*kr**-1*z+h*y, b*nr*kr**-1*z-h*y
    (a*z0-q0-top).check_zero()
    (b*z1-q2-bottom).check_zero()
    source = np.array([[(b-one)*z0-q11, -q12],
                       [-q12, (a-one)*z1-q22]], object)
    mix = np.array([[c, l], [l, c]], object)
    target = np.array([[bottom, zero], [zero, top]], object)
    for term in (mix @ source - target @ mix).flat:
        term.check_zero()
    # Equation (5) for the two single paths.
    (z0+q0-(a+one)*nr**-1*x+hp).check_zero()
    (z1+q2+(b+one)*nr**-1*x-hm).check_zero()
    plus = (d+one+one+one)*p1**-2
    minus = (d-one-one-one)*m1**-2
    u = (b-one)*nr**-1*x+plus*hp
    w = -a*nr**-1*x-m1**2*p1**-2*hp
    v = nr*gp*x
    f = p1**-2
    middle = a*nr**-1*x-hm
    # Weight one. Output slots are sorted by t+s, then by s.
    n = np.array([[u, zero, v], [zero, middle, zero], [v, zero, w]], object)
    q = np.array([[q0, zero, zero], [zero, q11, q12], [zero, q12, q22]], object)
    mix = np.array([[one, zero, zero], [zero, c, l], [zero, l, c]], object)
    s = np.array([[-f, gp, zero], [gp, f, zero], [zero, zero, one]], object)
    zs = np.array([[z0, zero, zero], [zero, z0, zero], [zero, zero, z1]], object)
    for term in (n @ mix @ s - mix @ zs - mix @ s @ q).flat:
        term.check_zero()
    # Weight two.
    u = b*nr**-1*x+p1**2*m1**-2*hm
    w = -(a-one)*nr**-1*x-minus*hm
    v = nr*gm*x
    f = m1**-2
    middle = -b*nr**-1*x+hp
    n = np.array([[u, zero, v], [zero, middle, zero], [v, zero, w]], object)
    q = np.array([[q11, q12, zero], [q12, q22, zero], [zero, zero, q2]], object)
    mix = np.array([[c, l, zero], [l, c, zero], [zero, zero, one]], object)
    s = np.array([[one, zero, zero], [zero, -f, gm], [zero, gm, f]], object)
    zs = np.array([[z0, zero, zero], [zero, z1, zero], [zero, zero, z1]], object)
    for term in (n @ mix @ s - mix @ zs - mix @ s @ q).flat:
        term.check_zero()
