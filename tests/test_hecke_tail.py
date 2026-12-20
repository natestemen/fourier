"""Positional support witnesses and the hyperbolic strip law."""
from itertools import permutations
from math import cosh, exp, prod, sinh, sqrt, tanh

import numpy as np
import pytest

from experiments import hecke_barrier as hb


def last_law(lengths, endpoints, t):
    bracket = lambda d: sinh(t*d)
    return np.array([
        bracket(a)/bracket(sum(lengths))*prod(
            bracket(x-y+b)/bracket(x-y)
            for j, (b, y) in enumerate(zip(lengths, endpoints)) if j != i)
        for i, (a, x) in enumerate(zip(lengths, endpoints))
    ])


@pytest.mark.parametrize("t", [0.01, 0.3, 1.0])
@pytest.mark.parametrize("lengths,ends", [
    ((3, 2), (9, 4)),
    ((1, 3, 1), (8, 4, -5)),
    ((2, 3, 1), (10, 4, -2)),
])
def test_last_box_against_joint_plus_eigenvector(lengths, ends, t):
    multiset = tuple(j for j, a in enumerate(lengths) for _ in range(a))
    words = sorted(set(permutations(multiset)))
    penalty = np.zeros((len(words), len(words)))
    for col, w in enumerate(words):
        content = [ends[j]-lengths[j]+w[:i+1].count(j) for i, j in enumerate(w)]
        for i in range(len(w)-1):
            if w[i] != w[i+1]:
                d = content[i+1]-content[i]
                a = tanh(t)/tanh(d*t)
                penalty[col, col] += 1-a
                row = words.index(hb.swap(w, i, i+1))
                penalty[row, col] -= sqrt(1-a*a)
    values, u = np.linalg.eigh(penalty)
    assert abs(values[0]) < 1e-11 and values[1] > 1e-6
    actual = np.bincount([w[-1] for w in words], weights=u[:, 0]**2)
    np.testing.assert_allclose(actual, last_law(lengths, ends, t), atol=1e-11)


def derivative_square(d, t):
    if abs(d) == 1:
        return 0
    slope = (1-d*sinh(2*t)/sinh(2*d*t))/(cosh(t)**2*tanh(d*t))
    return slope**2/(1-(tanh(t)/tanh(d*t))**2)


def centered(n, t):
    y = hb.target(n, n-2, t)
    return (y-sinh(t)*np.eye(len(y)))/cosh(t)


def strip_shapes(w, h, middle, r):
    for top in range(r+1):
        for single in [0, 1]:
            bottom = r-top-single
            if not 0 <= bottom < w:
                continue
            shape = ((w+top,)+(w,)*(h-1)+(bottom+1,)
                     + (1,)*(middle-1+single))
            yield shape, (top, bottom, single)


@pytest.mark.parametrize("middle,r,t", [(1, 2, 0.2), (2, 2, 0.3), (1, 3, 0.6)])
def test_projected_identity_and_terminal_derivative(middle, r, t):
    # The prefix shape is (2) or (1,1). Its two choices change only
    # the first two positions of the permutation input.
    n = 2+middle+r
    f = hb.fourier(n, t)
    step = 1e-6
    slope = (centered(n, t+step)-centered(n, t-step))/(2*step)
    records = []
    for shape in hb.shapes(n):
        for _ in hb.tableaux(shape):
            for path in hb.tableaux(shape):
                c = hb.tableau_contents(path)
                records.append((shape, path, derivative_square(c[-1]-c[-2], t)))
    image_norms = []
    for w, h in [(2, 1), (1, 2)]:
        prefix = (w,)*h
        kappa = prefix+(1,)*middle
        sign = -1 if w == 1 else 1
        amplitudes = []
        for g in permutations(range(n)):
            if max(g[:2]) >= 2 or max(g[2:2+middle]) >= 2+middle:
                amplitudes.append(0)
                continue
            z = 1.
            for part, direction in [(g[:2], sign), (g[2:2+middle], -1),
                                    (g[2+middle:], 1)]:
                inv = sum(x > y for i, x in enumerate(part) for y in part[i+1:])
                z *= (direction*exp(direction*t))**inv
            amplitudes.append(z)
        data = np.array(amplitudes)/np.linalg.norm(amplitudes)
        out = f @ data
        image_norms.append(np.linalg.norm(slope @ out))
        expected = sum(z*z*sq for z, (_, _, sq) in zip(out, records))
        assert image_norms[-1]**2 == pytest.approx(expected, abs=1e-8)
        denominator = prod(hb.trace_weight(s, t)
                           for s in [prefix, (1,)*middle, (r,)])
        path_to_kappa, = (word for word in hb.tableaux(kappa)
                          if word[:2] == hb.tableaux(prefix)[0])
        for nu, _ in strip_shapes(w, h, middle, r):
            actual = sum(z*z for z, (shape, path, _) in zip(out, records)
                         if shape == nu and path[:2+middle] == path_to_kappa)
            assert actual == pytest.approx(hb.trace_weight(nu, t)/denominator, abs=1e-10)
    assert abs(image_norms[1]-image_norms[0]) > 1e-5


@pytest.mark.parametrize("w,h,middle,a,t", [(4, 2, 3, 1, 0.25),
                                            (7, 4, 2, 3, 0.15),
                                            (10, 2, 9, 2, 0.45)])
def test_trace_and_excess_column_bounds(w, h, middle, a, t):
    z = exp(-2*t)
    r = w+a
    lam, kappa = (w,)*h, (w,)*h+(1,)*middle
    beta = lambda shape: hb.trace_weight(shape, t)
    poch = lambda k: prod(1-z**i for i in range(1, k+1))
    expected = prod((1-z**j)/(1-z**(j+middle)) for j in range(w, w+h))
    assert beta(kappa)/(beta(lam)*beta((1,)*middle)) == pytest.approx(expected)
    total = 0
    for nu, (top, bottom, c) in strip_shapes(w, h, middle, r):
        actual = beta(nu)/(beta(kappa)*beta((r,)))
        j = top-a
        bound = z**(j*(a+j))*poch(r)/(poch(top)*poch(bottom)*poch(c))
        assert actual <= bound+1e-10
        total += actual
    assert total == pytest.approx(1.)
