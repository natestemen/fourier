"""Finite-dimensional checks of the Hahn transform and its clean spin cascade.

The dense path simulation is exponential in the number of spin halves.
The reversible circuit only traverses those halves once in each stage.
See docs/qft/recoupling/hahn-circuit.md.
"""

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import asin, comb, cos, sin, sqrt

import numpy as np


@dataclass(frozen=True)
class Lattice:
    """Common-height rectangle parameters in the order R, S, alpha, beta."""

    r: int
    s: int
    a: int
    b: int
    p: int = 1

    def __post_init__(self):
        if min(self.r, self.s, self.a, self.b) < 0 or self.p < 1:
            raise ValueError("nonnegative widths and positive height required")
        if self.r + self.b != self.s + self.a:
            raise ValueError("inconsistent margins")

    @property
    def shift(self):
        return max(0, self.r-self.a)

    @property
    def n(self):
        return min(self.r, self.s, self.a, self.b)+self.p-1

    @property
    def alpha(self):
        return abs(self.a-self.r)

    @property
    def beta(self):
        return abs(self.r-self.s)

    def weights(self):
        """Exact hypergeometric weights before normalization, in increasing x."""
        return tuple(comb(self.r+self.p-1, x)*comb(self.b+self.p-1, self.s+self.p-1-x)
                     for x in range(self.shift, self.shift+self.n+1))


def hahn_matrix(params):
    """Evaluate positive-parameter 3F2 exactly, reverse degrees, then sign."""
    n, a, b = params.n, params.alpha, params.beta
    weights = [comb(a+t, t)*comb(b+n-t, n-t) for t in range(n+1)]
    result = np.empty((n+1, n+1))
    for ell in range(n+1):
        row = []
        for t in range(n+1):
            value = term = Fraction(1)
            for i in range(min(ell, t)):
                term *= Fraction((i-ell)*(i+ell+a+b+1)*(i-t),
                                 (i+a+1)*(i-n)*(i+1))
                value += term
            row.append((-1)**(ell+n-t)*value)
        norm = sum(w*q*q for w, q in zip(weights, row, strict=True))
        result[n-ell, :] = [float(q)*sqrt(float(w/norm))
                            for w, q in zip(weights, row, strict=True)]
    return result


def _pair(numer, denom, bits):
    """Nonnegative cosine and sine pair, with optional angle rounding."""
    if not 0 <= numer <= denom or not denom:
        raise ValueError("invalid squared cosine")
    if numer == 0 or numer == denom or bits is None:
        return sqrt(numer/denom), sqrt((denom-numer)/denom)
    angle = round((1 << bits)*asin(sqrt((denom-numer)/denom)))/(1 << bits)
    return cos(angle), sin(angle)


def _peel_path(doubled_j, n, path, bits):
    """Coefficient in the recursively prepared conditional path, given total J."""
    final = doubled_j + sum(path)
    if not doubled_j - n <= final <= doubled_j + n:
        return 0.
    amp = 1.
    for t, delta in zip(range(n, 0, -1), reversed(path), strict=True):
        if abs(final-doubled_j) > t:
            return 0.
        c, s = _pair((final+t-doubled_j)*(final+t+doubled_j+2), 4*t*(final+1), bits)
        amp *= c if delta == 1 else s
        if not amp:
            return 0.
        final -= delta
    assert final == doubled_j
    return amp


def spin_cascade(params, bits=None):
    """Return the full success block and the all-workspace isometry residual.

    Columns run over t = x - xmin. Rows of the larger path space are sequences
    of increments of twice the partial spin, with total J determined by them.
    The target path columns are the coherent decoder's preimages of zero.
    """
    n = params.n
    j = n + params.alpha + params.beta  # all spin labels are doubled
    magnet = params.alpha - params.beta
    evolved = defaultdict(lambda: np.zeros(n+1))
    for x in range(n+1):
        state = {((), x, magnet-n+2*x): 1.}
        for stage in range(n):
            new = defaultdict(float)
            for (path, left, m), value in state.items():
                current = j + sum(path)
                up, down = _pair(n-stage-left, n-stage, bits)
                for sigma, dicke in ((1, up), (-1, down)):
                    if not dicke:
                        continue
                    new_m = m+sigma
                    # Rows (J+1/2,J-1/2) and columns (up,down)
                    # form [c s; -s c] in a fixed final-weight block.
                    c, s = _pair(current+new_m+1, 2*(current+1), bits)
                    plus, minus = (c, -s) if sigma == 1 else (s, c)
                    for delta, cg in ((1, plus), (-1, minus)):
                        if cg:
                            new[path+(delta,), left-int(sigma < 0), new_m] += value*dicke*cg
            state = new
        for (path, left, m), v in state.items():
            assert left == 0 and m == magnet
            evolved[path][x] += v

    # Include paths of nonzero decoder amplitude even when rounding may have
    # suppressed all corresponding input amplitudes.
    for y in range(n+1):
        for negative in combinations(range(n), y):
            path = tuple(-1 if i in negative else 1 for i in range(n))
            _ = evolved[path]
    raw = np.stack(tuple(evolved.values()))
    decoder = np.zeros_like(raw)
    for i, path in enumerate(evolved):
        decoder[i, path.count(-1)] = _peel_path(j, n, path, bits)
    target = hahn_matrix(params)
    residual = np.linalg.norm(raw-decoder @ target, ord=2)
    return decoder.T @ raw, residual


def exterior(matrix, p):
    """Small reference for an antisymmetrized tensor power, sorted ascending."""
    labels = tuple(combinations(range(len(matrix)), p))
    return np.array([[np.linalg.det(matrix[np.ix_(a,b)]) for b in labels] for a in labels])


if __name__ == "__main__":
    for case in (Lattice(3, 3, 3, 3), Lattice(5, 4, 3, 2, 3), Lattice(2, 4, 5, 7, 2)):
        matrix = hahn_matrix(case)
        print(case, "path residual", spin_cascade(case)[1],
              "20-bit residual", spin_cascade(case, 20)[1])
        print("ground row deviation", np.max(abs(matrix[0]**2 -
                    np.array(case.weights())/sum(case.weights()))))
