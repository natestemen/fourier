"""Crossed 9j blocks for rectangular margins as a single exterior Hahn map.

The fast algebra needs only subset labels and a one-particle transform.
The full matrices and Haar polynomials below are dense validation tools.
"""
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import comb, factorial, prod, sqrt

import numpy as np
from scipy.special import eval_jacobi

if __package__:
    from .hahn_circuit import Lattice, hahn_matrix, exterior
    from .square_recoupling import kernel
else:
    from hahn_circuit import Lattice, hahn_matrix, exterior
    from square_recoupling import kernel


def _trim(seq):
    return tuple(i for i in seq if i)


def _pad(shape, n):
    return shape + (0,)*(n-len(shape))


def _complement(shape, w, p):
    return _trim(w-i for i in reversed(_pad(shape, p)))


def _unshift(subset):
    return _trim(v-i for i, v in reversed(tuple(enumerate(subset))))


def _vandermonde(seq):
    return prod(x-y for i, x in enumerate(seq) for y in seq[i+1:])


def hook_density(shape):
    coords = tuple(a+len(shape)-i-1 for i, a in enumerate(shape))
    return Fraction(_vandermonde(coords), prod(map(factorial, coords)))


def weyl_dimension(shape, n):
    coords = tuple(a+n-i-1 for i, a in enumerate(_pad(shape, n)))
    return _vandermonde(coords)//prod(map(factorial, range(n)))


def _schur(shape, variables):
    if not shape:
        return 1.
    degrees = [a+len(variables)-i-1 for i, a in enumerate(_pad(shape, len(variables)))]
    return np.linalg.det(np.power(variables[None,:], np.array(degrees)[:,None])) / (
        _vandermonde(variables))


@dataclass(frozen=True)
class Rectangles:
    """The last two heights may be larger when opposite margins agree."""
    r: int
    s: int
    a: int
    b: int
    p: int
    extra: int = 0

    def __post_init__(self):
        if min(self.r, self.s, self.a, self.b, self.extra) < 0 or self.p < 1:
            raise ValueError("need nonnegative widths and extra height, positive p")
        if self.r+self.b != self.s+self.a:
            raise ValueError("unequal totals")
        if self.extra and self.r != self.s:
            raise ValueError("extra height requires identical margin pairs")

    @property
    def q(self):
        return self.p+self.extra

    @property
    def margins(self):
        return tuple(_trim((w,)*n) for w, n in (
            (self.r,self.p), (self.s,self.p), (self.a,self.q), (self.b,self.q)))

    @property
    def lattice(self):
        return Lattice(self.r, self.s+self.extra, self.a, self.b+self.extra, self.p)

    @property
    def dimension(self):
        return comb(self.lattice.n+1, self.p)

    def subsets(self):
        return combinations(range(self.lattice.n+1), self.p)

    def incoming(self, positions):
        """Decode lattice positions to kappa, xi, eta and omega."""
        lo = self.lattice.shift
        kap = _unshift(tuple(i+lo for i in positions))
        xi = _complement(kap, self.r, self.p)
        eta = _complement(kap, self.s, self.p)
        om = _complement(xi, self.a, self.q)
        assert om == _complement(eta, self.b, self.q)
        return kap, xi, eta, om

    def outgoing(self, positions):
        lower = _pad(_unshift(positions), self.p)
        upper = tuple(self.r+self.b-d for d in reversed(lower))
        return _trim(upper+(self.b,)*self.extra+lower)

    def input_modes(self, kap):
        return tuple(i+t-self.lattice.shift for i, t in enumerate(reversed(_pad(kap,self.p))))

    def output_modes(self, t):
        return tuple(i+x for i, x in enumerate(reversed(_pad(t[self.q:],self.p))))

    def matrix(self):
        return exterior(hahn_matrix(self.lattice), self.p)

    def compare_young(self):
        ins, outs, direct = kernel(*self.margins)
        cols = {x[:4]: i for i, x in enumerate(ins)}
        rows = {y.t: i for i, y in enumerate(outs)}
        assert len(cols) == len(rows) == len(ins) == len(outs) == self.dimension
        i = [rows[self.outgoing(y)] for y in self.subsets()]
        j = [cols[self.incoming(x)] for x in self.subsets()]
        return float(np.max(abs(self.matrix()-direct[np.ix_(i,j)])))

    def radial_columns(self, angles):
        """Evaluate the independent four-corner character contraction."""
        x = np.asarray(angles)
        c, s = np.sqrt(x), np.sqrt(1-x)
        z = x/(1-x)
        result = []
        for subset in self.subsets():
            kap, xi, eta, om = self.incoming(subset)
            value = sqrt(prod(hook_density(k) for k in (kap, xi, eta, om)))
            value /= weyl_dimension(xi,self.p)*weyl_dimension(xi,self.q)
            value *= (-1)**sum(eta)
            if self.extra:
                value *= prod(c**(self.r+self.b))*_schur(xi, 1/z)
            else:
                value *= prod(c**(self.a-self.r)*s**(self.r+self.s))*_schur(kap, z)
            result.append(value)
        return np.asarray(result)

    def radial_rows(self, angles):
        """Independently normalize the continuous Jacobi determinant by Haar norm."""
        x = np.asarray(angles)
        d, e = self.lattice.alpha, self.lattice.beta
        k = self.lattice.n
        f = factorial
        polynomials = np.array([
            sqrt((2*i+d+e+1)*f(i)*f(i+d+e)/(f(i+d)*f(i+e))) *
            eval_jacobi(i, e, d, 2*x-1) for i in range(k+1)])
        norm = prod(sqrt(2*i+self.extra+1)*comb(2*i+self.extra,i) for i in range(self.p))
        prefactor = ((-1)**(self.p*max(0,self.s-self.r)) *
                     prod(x**(d/2)*(1-x)**((e-self.extra)/2)) / (_vandermonde(x)*norm))
        result = []
        for y in self.subsets():
            t = self.outgoing(y)
            degrees = [k-i for i in y]
            value = sqrt(hook_density(t)/weyl_dimension(t,self.p+self.q))
            result.append(value*prefactor*np.linalg.det(polynomials[degrees,:]))
        return np.asarray(result)

    def radial_error(self, angles):
        f, g = self.radial_columns(angles), self.radial_rows(angles)
        return float(np.linalg.norm(self.matrix() @ f - g)/np.linalg.norm(g))


if __name__ == "__main__":
    for case in [Rectangles(2,2,2,2,2), Rectangles(2,1,2,1,2), Rectangles(1,1,2,2,2,1)]:
        print(case, "dimension", case.dimension, "Young error", case.compare_young())
    for case in [Rectangles(5,5,5,5,2), Rectangles(4,3,5,4,3), Rectangles(4,4,5,5,3,2)]:
        print(case, "dimension", case.dimension, "relative radial error",
              case.radial_error(np.linspace(.16,.91,case.p)))
