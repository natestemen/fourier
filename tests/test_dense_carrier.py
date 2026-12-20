"""Independent Young checks of the two square seeds and the weighted GT law."""

from fractions import Fraction
from itertools import combinations_with_replacement, product
from math import comb, prod, sqrt
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from pieri_stream import skew_weight  # noqa: E402
from strip_exchange import _paths  # noqa: E402


def _inv(word):
    return sum(x > y for j, y in enumerate(word) for x in word[:j])


def _v(path, d):
    counts = [0]*(2*d)
    w, power = 1., 0
    for j in range(1, d+1):
        run = path[(j-1)*d:j*d]
        if len({r for r, c in run}) != d:
            return 0.
        for r, c in run:
            counts[r-1] += 1
            if r <= d:
                g = 2*(c-r)+d-j
                w /= sqrt(g*(g+1))
                power += j
        if any(a+b != j for a, b in zip(counts[:d], counts[::-1])):
            return 0.
        # Transpose converts the negative strip gauge to positive coordinates.
        w *= abs(skew_weight([c-r for r, c in run], -1))
    return w*(-1)**(power+_inv([(c-r, r) for r, c in path]))


def _seed(paths, a, vertical):
    d = len(a)
    if vertical:
        v = np.array([_v(p, d) for p in paths])
        runs = [sum(k >= j for k in a) for j in range(1, d+1)]
    else:
        v = np.array([_v([(c, r) for r, c in p], d)*(-1)**_inv(p)
                      for p in paths])
        runs = a

    # Largest possible number of upper cells in every prefix.
    extremal, bottom = [], []
    sizes = [0]*d
    for j, width in enumerate(runs, 1):
        for i in range(1, width+1):
            extremal.append((i, d+j) if vertical else (j, d+i))
        for i in range(d-width):
            sizes[i] += 1
            cell = (i+1, sizes[i]) if vertical else (sizes[i], i+1)
            bottom.append(cell)
            extremal.append((d+cell[0], cell[1]))

    # Longest word on the bottom diagram, with the same embedding on both axes.
    exponent = sum(i*(d-width) for i, width in enumerate(reversed(runs)))
    if vertical:
        exponent += comb(len(bottom), 2)+_inv([(c, r) for r, c in bottom])
    entry = v[paths.index(extremal)]
    assert abs(entry) > 0
    return (-1)**exponent*np.sign(entry)*v/np.linalg.norm(v)


def _young(paths):
    positions = {tuple(p): i for i, p in enumerate(paths)}
    matrices = []
    for k in range(len(paths[0])-1):
        a, b = [], []
        for i, p in enumerate(paths):
            r, c = p[k]
            s, t = p[k+1]
            a.append(1/(t-s-c+r))
            b.append(positions.get(tuple(p[:k]+[p[k+1], p[k]]+p[k+2:]), i))
        x = np.array(a)
        matrices.append((x, np.sqrt(1-x*x), b))

    def act(k, vector):
        x, y, b = matrices[k]
        return x*vector+y*vector[b]

    return act


def _check_jm(act, vector, seed):
    # J_{k+1}=s_k J_k s_k + s_k.
    def jm(k, v):
        if k == 0:
            return np.zeros_like(v)
        w = act(k-1, v)
        return act(k-1, jm(k-1, w))+w

    for k, (r, c) in enumerate(seed):
        np.testing.assert_allclose(jm(k, vector), (c-r)*vector, atol=2e-13)


@pytest.mark.parametrize("d", [1, 2, 3])
def test_both_seeds_and_relative_sign(d):
    col = [(r, c) for c in range(1, d+1) for r in range(1, d+1)]
    row = sorted(col)
    for b in combinations_with_replacement(range(d+1), d):
        a = [d-i for i in b]
        end = tuple([d+i for i in a]+[i for i in reversed(b) if i])
        paths = [list(zip(rows, [r+x for r, x in zip(rows, contents)]))
                 for rows, contents in _paths((d,)*d, end)]
        act = _young(paths)
        v, h = _seed(paths, a, True), _seed(paths, a, False)
        _check_jm(act, v, col)
        _check_jm(act, h, row)
        # The leading coefficient along a reduced word survives all swaps.
        order = col.copy()
        expected = 1.
        for i, cell in enumerate(row):
            for k in reversed(range(i, order.index(cell))):
                (r, c), (s, t) = order[k:k+2]
                expected *= sqrt(1-1/(t-s-c+r)**2)
                v = act(k, v)
                order[k:k+2] = order[k:k+2][::-1]
        assert h @ v == pytest.approx(expected, abs=2e-13)


def _weight(d, rank, x):
    # Product over all boxes of the rank-dependent factor.
    return Fraction(1, prod((3*d-rank-2*t)*(3*d-rank-2*t+1)
                            for i, y in enumerate(reversed(x), 1)
                            for t in range(1-i, y+1)))


def _intervals(x):
    return [range(lo+1, hi+1) for lo, hi in zip(x, x[1:])]


def _mass(d, x):
    j = len(x)
    if j == 1:
        return _weight(d, j, x)
    return sum(_mass(d, y)*_weight(d, j, x)/_weight(d, j, y)
               for y in product(*_intervals(x)))


def _kernel(d, x):
    a = 3*d-len(x)

    def u(t):
        return t*(a-1-t)

    def card(z, i):
        return prod(Fraction(z-u(b), u(x[i])-u(b))
                    for j, b in enumerate(x) if i != j)

    def row(t):
        return [sum(card(u(t), i)-card(u(t-1), i)
                    for i in range(j, len(x))) for j in range(1, len(x))]

    def scale(t):
        return abs(prod(u(t-1)+.5-u(s) for s in x))

    return row, scale


@pytest.mark.parametrize("d,x", [(3, (-3, 0, 2)), (4, (-4, -2, 0, 3)),
                                  (5, (-5, -4, -2, 1, 3)), (6, (-4, 0, 3, 5))])
def test_prefix_conditioning(d, x):
    row, scale = _kernel(d, x)
    intervals = _intervals(x)
    maxima = np.array([max(map(scale, group)) for group in intervals])
    mass = _mass(d, x)
    for y in product(*intervals):
        expected = _mass(d, y)*_weight(d, len(x), x)/_weight(d, len(x), y)/mass
        matrix = np.array([row(t) for t in y], dtype=float)
        assert np.linalg.det(matrix) == pytest.approx(float(expected), rel=1e-11)
        # Off-diagonal factors can be represented exactly on small examples.
        scaled = matrix*maxima/np.array([scale(t) for t in y])[:, None]
        u = scaled-np.diag(np.diag(scaled))
        v = np.eye(len(y))
        pivots = []

        def solve(lo, hi, g):
            if lo+1 == hi:
                q = scaled[lo, lo]+u[lo] @ g @ v[:, lo]
                pivots.append(q*scale(y[lo])/maxima[lo])
                return np.outer(v[:, lo], u[lo])/q
            mid = (lo+hi)//2
            left = solve(lo, mid, g)
            right = solve(mid, hi, g-g @ left @ g)
            return left+(v-left @ g) @ right @ (v-g @ left)

        gamma = solve(0, len(y), v)
        np.testing.assert_allclose(gamma, np.linalg.solve(scaled, u), atol=1e-12)
        assert min(pivots) > 0
        assert prod(pivots) == pytest.approx(float(expected), rel=1e-11)


def test_contour_kernel():
    # Real parts on the positive vertical ray account for both halves.
    from scipy.integrate import quad
    d, x = 5, (-5, -4, -1, 0, 4)
    row, scale = _kernel(d, x)

    def u(t):
        return t*(3*d-len(x)-1-t)

    def poly(z):
        return prod(z-u(s) for s in x)

    for j, group in enumerate(_intervals(x)):
        c = u(max(group, key=scale)-1)+.5

        def cumulative(a):
            def f(y):
                z = c+1j*y
                return (poly(a)/((z-a)*poly(z))).real

            return (a > c)+quad(f, 0, np.inf, epsabs=1e-11)[0]/np.pi

        for t in range(x[0]+1, x[-1]+1):
            value = cumulative(u(t))-cumulative(u(t-1))
            assert value == pytest.approx(float(row(t)[j]), abs=1e-10)


def test_compensated_dyadic_quadrature():
    """Use fixed Chebyshev samples and integrate the phase analytically."""
    from scipy.special import spherical_jn
    # Two clusters and one wide interval. Rowwise rescaling is necessary.
    d, x = 128, (*range(-70, -15), *range(90, 105))

    def u(t):
        return t*(3*d-len(x)-1-t)

    nodes = tuple(map(u, x))

    def scaled_product(t):
        return prod(abs(2*u(t-1)+1-2*z) for z in nodes)

    def exact(v, j):
        return sum(prod(Fraction(v-z, pole-z) for z in nodes if z != pole)
                   for pole in nodes[j:])

    degree = 36
    k = np.arange(degree)
    cheb = np.cos(np.pi*(k+.5)/degree)
    to_legendre = np.linalg.inv(np.polynomial.legendre.legvander(cheb, degree-1))
    panels = [(0., 2.**-5)]+[(2.**p, 2.**(p+1)) for p in range(-5, 25)]
    for j in [1, 54, 55, 56, 60, 69]:
        group = _intervals(x)[j-1]
        best = max(group, key=scaled_product)
        c = u(best-1)+.5
        delta = c-np.array(nodes)
        blocks = []
        for left, right in panels:
            s = right-left
            if np.sum(s*s/(s*s+delta**2)) > 64:
                continue
            sigma = np.sum(delta/(s*s+delta**2))
            mid, radius = (left+right)/2, s/2
            y = mid+radius*cheb
            # Integrals of Legendre polynomials against the panel frequency.
            omega = sigma*radius
            moments = 2*(-1j*np.sign(omega))**k*spherical_jn(k, abs(omega))
            weights = radius*(moments @ to_legendre)*np.exp(1j*sigma*(y-mid))
            weights *= np.prod(abs(delta)/(delta+1j*y[:, None]), axis=1)
            blocks.append((c+1j*y, weights))

        for t in [-69, -16, -15, -2, 35, 54, 90, 91, 103, best]:
            def integral(v):
                ratio = prod((v-z)/abs(u(t-1)+.5-z) for z in nodes)
                return ratio*sum((w @ (1/(z-v))).real for z, w in blocks)/np.pi

            got = (t == best)+integral(u(t))-integral(u(t-1))
            expected = ((exact(u(t), j)-exact(u(t-1), j))
                        *Fraction(scaled_product(best), scaled_product(t)))
            assert got == pytest.approx(float(expected), rel=2e-10, abs=2e-10)
