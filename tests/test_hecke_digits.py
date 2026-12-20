"""Whole-digit Helmert gates, simultaneous prefix transport and its residual."""

from itertools import permutations
from math import factorial, sqrt, tanh

import numpy as np
import pytest

from experiments import hecke_barrier as hb


def digits(word):
    return tuple(sum(z < x for z in word[:i]) for i, x in enumerate(word) if i)


def helmert(j, t, sign=1):
    x = np.arange(j)
    a = np.exp(-sign*t*x)
    a /= np.linalg.norm(a)
    p = np.cumsum(a*a)
    h = np.zeros((j, j))
    h[0] = a
    for y in range(1, j):
        h[y, y] = sqrt(p[y-1]/p[y])
        h[y, :y] = -a[:y]*a[y]/sqrt(p[y-1]*p[y])
    return h * sign**(j-1-x)


def rectangles(j, t):
    """Level-wise disjoint rectangles, no lower triangle enumeration."""
    a = np.exp(-t*np.arange(j))
    a /= np.linalg.norm(a)
    p = np.cumsum(a*a)
    mat = np.diag(np.r_[0., np.sqrt(p[:-1]/p[1:])])
    mat[0] = a
    level = 1
    while level < j:
        layer = np.zeros((j, j))
        for first in range(0, j-level, 2*level):
            mid, last = first+level, min(first+2*level, j)
            b = a[mid:last]/np.sqrt(p[mid-1:last-1]*p[mid:last])
            assert np.linalg.norm(b)*np.linalg.norm(a[first:mid]) < 1+1e-12
            # Stable form of the telescoping mass used in the circuit.
            weight = np.sum(a[mid:last]**2)/(p[mid-1]*p[last-1])
            np.testing.assert_allclose(b @ b, weight, rtol=1e-12, atol=0.)
            layer[mid:last, first:mid] = -np.outer(b, a[first:mid])
        mat += layer
        level *= 2
    return mat


@pytest.mark.parametrize("j", [2, 3, 8, 13, 47])
@pytest.mark.parametrize("t", [-1.1, -1e-12, 0., .28, 1.2])
def test_rectangles(j, t):
    h = helmert(j, t)
    np.testing.assert_allclose(rectangles(j, t), h, atol=1e-13, rtol=0.)
    np.testing.assert_allclose(h.T @ h, np.eye(j), atol=1e-13, rtol=0.)


def stage(n, t):
    """First two states are +/- on digit two. Stop after first contrast."""
    words = list(permutations(range(n)))
    code = np.array([digits(g) for g in words])
    size = factorial(n)
    result = np.eye(size)
    for i in range(n-1):
        step = np.eye(size)
        for sign in (1, -1):
            if i == 0 and sign < 0:
                continue
            h = helmert(i+2, t, sign)
            for x in np.where(code[:, i] == 0)[0]:
                if i and (code[x, 0] != (sign < 0) or code[x, 1:i].any()):
                    continue
                ids = np.where(np.all(np.delete(code-code[x], i, axis=1) == 0, axis=1))[0]
                ids = ids[np.argsort(code[ids, i])]
                step[np.ix_(ids, ids)] = h
        result = step @ result
    return result, code


def weight_projector(n, d, t, sign):
    words = list(permutations(range(n)))
    root = sign*np.exp(sign*t)
    v = np.array([root**sum(g[i] > g[j] for j in range(d) for i in range(j))
                  for g in words])
    same = np.array([[g[d:] == h[d:] for g in words] for h in words])
    p = np.outer(v, v)*same
    return p*(len(v)/factorial(d)/np.trace(p))


def gauge(n, t):
    return stage(n, 0.)[0].T @ stage(n, t)[0]


@pytest.mark.parametrize("n", range(2, 6))
@pytest.mark.parametrize("t", [-.27, .13, .71])
def test_whole_extreme_frames(n, t):
    b = gauge(n, t)
    w = hb.fourier(n, 0.).T @ hb.fourier(n, t)
    res = w @ b.T
    eye = np.eye(len(w))
    np.testing.assert_allclose(b @ b.T, eye, atol=1e-13)
    for sign in (1, -1):
        for d in range(2, n+1):
            pt = weight_projector(n, d, t, sign)
            p0 = weight_projector(n, d, 0., sign)
            np.testing.assert_allclose(b @ pt @ b.T, p0, atol=1e-13)
            np.testing.assert_allclose(res @ p0, p0 @ res, atol=1e-13)
        last = weight_projector(n, n-1, t, sign)
        np.testing.assert_allclose((w-b) @ last, 0., atol=1e-13)
    if n <= 3:
        np.testing.assert_allclose(res, eye, atol=1e-13)
    else:
        assert np.linalg.norm(res-eye) > .01


def off_size(a, word_values):
    return np.linalg.norm(a*(word_values[:, None] != word_values))/sqrt(len(a))


@pytest.mark.parametrize("t", [-.3, .035, .12, .48])
def test_moving_site(t):
    n, i = 5, 3
    size = factorial(n)
    words = np.array(list(permutations(range(n))))
    f0 = hb.fourier(n, 0.)
    w = f0.T @ hb.fourier(n, t)
    b = gauge(n, t)
    r = w @ b.T
    e = np.eye(size)-sum(weight_projector(n, 3, 0., s) for s in (1, -1))
    np.testing.assert_allclose(e @ r, r @ e, atol=1e-13)
    reg = (hb.regular(n, i, t)[0]-np.sinh(t)*np.eye(size))/np.cosh(t)
    young = hb.young_in_group(n, i, t)
    s = hb.regular(n, i, 0.)[0]
    np.testing.assert_allclose((b.T @ reg-reg @ b.T) @ e, 0., atol=1e-13)
    np.testing.assert_allclose((young @ r-r @ reg) @ e, 0., atol=1e-13)
    for op, mass in [(r, 2/3), (w, 1.)]:
        err = np.linalg.norm(young-s, 2)
        factor = 1+1/np.cosh(t)+abs(tanh(t))
        assert factor*off_size(op, words[:, i]) >= sqrt(mass)*(abs(tanh(t))-err)-1e-13
        assert off_size(op, words[:, i+1]) >= sqrt(mass)*(1-1/np.cosh(t))/32-1e-13


@pytest.mark.parametrize("t", [-8., -.35, 0., .2, 1., 3., 12.])
def test_all_parameter_motion_witness(t):
    """Use centered Young blocks so large Hecke words need never be multiplied."""
    n = 5
    size = factorial(n)
    w = np.array(list(permutations(range(n))))
    f = hb.fourier(n, 0.)
    s = hb.regular(n, 3, 0.)[0]
    # Evaluate b via the centered formula, avoiding cancellation at large |t|.
    block = np.zeros((size, size))
    labels = [(a, p, q) for a in hb.shapes(n) for p in hb.tableaux(a)
              for q in hb.tableaux(a)]
    for i, (a, p, q) in enumerate(labels):
        content = hb.tableau_contents(q)
        d = content[4]-content[3]
        block[i, i] = tanh(t)/tanh(d*t) if t else 1/d
        if abs(d) > 1:
            k = labels.index((a, p, hb.swap(q, 3, 4)))
            block[k, i] = sqrt(1-block[i, i]**2)
    b = f.T @ block @ f
    e = np.eye(size)-sum(weight_projector(n, 3, 0., sign) for sign in (1, -1))
    for proj in [np.eye(size), e]:
        c = 1/np.cosh(t)
        bound = (c+(1-c)/16)*sqrt(np.trace(proj)/size)
        assert off_size(b @ proj, w[:, 4]) >= bound-1e-13
        np.testing.assert_allclose(off_size(s @ proj, w[:, 4]),
                                   sqrt(np.trace(proj)/size), atol=1e-13)
