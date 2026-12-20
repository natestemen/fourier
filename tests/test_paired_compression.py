"""Physical pair extraction, deformed spin transport and its gauge."""

from functools import lru_cache
from itertools import permutations
from math import factorial, prod, sqrt

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from experiments.panel_swap import _chain_basis
from experiments.square_batch import coefficient, generator


def _lowerers(x):
    n = 1 << len(x)
    ops = np.zeros((len(x), n, n))
    for i in range(len(x)):
        for z in range(n):
            bit = 1 << i
            if z & bit:
                ops[i, z ^ bit, z] = coefficient(x, z, i)
    return ops


def _triangular(x, y):
    d = np.subtract(y, x)
    a = np.sqrt(1+1/d)
    b = np.sqrt(1-1/d)

    def diag(h):
        return np.diag([prod(t for i, t in enumerate(h) if z >> i & 1)
                        for z in range(1 << len(x))])

    D = np.einsum("i,ijk->jk", 1/d, _lowerers(x))
    A, B = diag(a), diag(b)
    return np.block([[prod(b)*A, np.zeros_like(A)], [-B @ D, B]])


def _at_infinity(x):
    f = np.sum(_lowerers(x), axis=0)
    return np.block([[f, np.eye(len(f))], [np.zeros_like(f), f]])


def _transport(x, y):
    d = np.subtract(y, x)
    n = 1 << len(x)
    a = np.zeros((2*n, 2*n))
    for i, delta in enumerate(d):
        for z in range(n):
            if z >> i & 1:
                h = coefficient(x, z, i)
                others = coefficient((*x, y), z, len(x), (i,))
                value = h / (2 * abs(delta) * sqrt(delta**2-1) * others)
                dest = (z ^ (1 << i)) + n
                a[dest, z], a[z, dest] = value, -value
    return a


@pytest.mark.parametrize("x,y", [
    ((0,), 1.1), ((-3, 0), 5), ((0, 2, 5), 8), ((-3, -2, -1, 1), 6),
    ((-4, -3, -2, 1, 3), 4.5), ((1, 2, 7), -1.), ((0, 1, 6, 8), 2.5),
])
def test_triangular_and_analytic_connection(x, y):
    base = _at_infinity(x)
    target = np.sum(_lowerers((*x, y)), axis=0)
    m = _triangular(x, y)
    np.testing.assert_allclose(m @ base, target @ m, atol=1e-13)
    np.testing.assert_allclose(m @ base.T, target.T @ m, atol=1e-13)
    h = 1e-6
    l = (_triangular(x, y+h)-_triangular(x, y-h)) @ np.linalg.inv(m)/(2*h)
    np.testing.assert_allclose(_transport(x, y), (l-l.T)/2, atol=1e-9)


@lru_cache(None)
def _sweep(x):
    """Transport in reciprocal distance from infinity, including gap one."""
    if len(x) <= 1:
        return np.eye(1 << len(x))
    old = x[:-1]
    cut = x[-2]
    # t=(y-cut)^(-1), then t=sin(theta)^2 to remove both endpoints.
    n = 1 << len(x)

    def rhs(theta, col):
        sn, cs = np.sin(theta), np.cos(theta)
        if min(sn, cs) < 1e-7:
            theta = max(1e-7, min(theta, np.pi/2-1e-7))
            sn, cs = np.sin(theta), np.cos(theta)
        y = cut + 1/sn**2
        return (-2*cs/sn**3 * (_transport(old, y) @ col.reshape(n, n))).ravel()

    init = np.kron(np.eye(2), _sweep(old))
    # Stop just short of the endpoint to avoid floating point cancellation.
    stop = np.arcsin(np.sqrt(1/(x[-1]-cut)))
    eps = 5e-5 if x[-1]-cut == 1 else 0.
    sol = solve_ivp(rhs, (0, stop-eps), init.ravel(), method="DOP853",
                    rtol=1e-11, atol=1e-13)
    assert sol.success
    value = sol.y[:, -1]
    if eps:
        k1 = rhs(stop-eps, value)
        value = value+eps*rhs(stop-eps/2, value+eps*k1/2)
    return value.reshape(n, n)


@pytest.mark.parametrize("x", [(0, 2, 4), (0, 1, 4), (-2, -1, 0, 1), (-3, 0, 1, 4)])
def test_full_transport_with_fused_chains(x):
    u = _sweep(x)
    bare = np.zeros_like(u)
    for i in range(len(x)):
        for j in range(len(u)):
            bare[j ^ (1 << i), j] = 1
    np.testing.assert_allclose(u @ bare, generator(x) @ u, atol=1e-9)
    np.testing.assert_allclose(u @ u.T, np.eye(len(u)), atol=1e-9)


def _words(labels):
    size = len(labels)
    for v in permutations(labels):
        p = sum(x > y for j, y in enumerate(v) for x in v[:j])
        yield v, (-1)**p / sqrt(factorial(size))


def _columns(counts, k):
    free = [i for i, c in enumerate(counts) if c == 1]
    columns = {}
    for bits in range(1 << len(free)):
        first = tuple(i for i, c in enumerate(counts)
                      if c == 2 or c == 1 and bits >> free.index(i) & 1)
        if len(first) != k:
            continue
        second = tuple(i for i, c in enumerate(counts) if c > (i in first))
        sign = (-1)**sum(a > b for a in first for b in second)
        columns[bits] = {a+b: sign*r*s for a, r in _words(first)
                         for b, s in _words(second)}
    return columns


@pytest.mark.parametrize("counts", [(1,)*5, (2, 0, 1, 1, 1), (1, 2, 1, 2, 0)])
def test_singleton_gauge_on_actual_signed_rows(counts):
    n = sum(counts)
    for k in range(n):
        left, right = _columns(counts, k), _columns(counts, k+1)
        for i, a in left.items():
            for j, b in right.items():
                value = sqrt((k+1)*(n-k))*sum(v*b.get(w, 0.) for w, v in a.items())
                assert abs(value - ((i ^ j).bit_count() == 1)) < 1e-12


@pytest.mark.parametrize("base,end", [
    ((2, 1), (3, 2, 1)), ((2, 1, 1), (4, 3, 2, 1)),
    ((4, 3, 1), (5, 4, 3, 1)), ((), (2, 1, 1, 1, 1)),
])
def test_transport_against_physical_split_overlaps(base, end):
    cells = [(i, j) for i, w in enumerate(end, 1)
             for j in range(1+(base[i-1] if i <= len(base) else 0), w+1)]
    free = [(i, j) for i, j in cells if sum(l == i for l, _ in cells) == 1]
    x = tuple(i-j for i, j in free)
    n = len(cells)
    u = _sweep(x)
    bare = np.zeros_like(u)
    for bit in range(len(x)):
        for z in range(len(u)):
            if z >> bit & 1:
                bare[z, z ^ (1 << bit)] = 1
    raising = u @ bare @ u.T

    def frame(k):
        labels, physical = _chain_basis(base, end, ((k, -1), (n-k, -1)))
        encoded = np.zeros((len(u), len(labels)))
        for j, (mid, _) in enumerate(labels):
            def old(c):
                return c[0] <= len(mid) and c[1] <= mid[c[0]-1]

            def key(c):
                return c[1]-c[0], c[0]

            mask = sum(1 << r for r, c in enumerate(free) if old(c))
            p = sum(key(a) > key(b) for a in cells if old(a)
                    for b in cells if not old(b))
            encoded[mask, j] = (-1)**p
        return encoded, physical

    for k in range(n):
        a, b = frame(k)
        c, d = frame(k+1)
        np.testing.assert_allclose(c.T @ raising @ a,
                                   sqrt((k+1)*(n-k))*(d.T @ b), atol=1e-9)
        if c.shape[1]:
            np.testing.assert_allclose(raising @ a, c @ (c.T @ raising @ a), atol=1e-9)


@pytest.mark.parametrize("x", [(1, 3, 6), (1, 2, 3, 8), (-2, 0, 2, 4)])
def test_wigner_probe_reproduces_every_polar(x):
    """Integrate over beta, with both azimuthal Fourier indices fixed."""
    from scipy.linalg import expm

    a = len(x)
    f = np.sum(_lowerers(x), axis=0)
    weights = np.array([i.bit_count() for i in range(len(f))])
    # Gauss-Legendre for Haar measure d(cos(beta))/2.
    nodes, mass = np.polynomial.legendre.leggauss(a+2)
    angles = np.arccos(nodes)
    action = [expm(t*(f-f.T)/2) for t in angles]
    probes = {}
    for twice_j in range(a % 2, a+1, 2):
        v = np.arange(1, twice_j+1)
        lower = np.diag(np.sqrt(v*(twice_j+1-v)), 1)
        wigner = [expm(t*(lower-lower.T)/2) for t in angles]
        offset = (a-twice_j)//2
        for k in range(offset, a-offset+1):
            pieces = []
            for m in range(offset, a-offset+1):
                pieces.append(sum(p*np.sqrt(twice_j+1)/2 * w[m-offset, k-offset]
                                  * op[np.ix_(weights == m, weights == k)]
                                  for w, op, p in zip(wigner, action, mass, strict=True)))
            probes[k, twice_j] = np.vstack(pieces)
    for k in range(a+1):
        for l in range(k, a+1):
            raised = np.linalg.matrix_power(f.T, l-k)[np.ix_(weights == l, weights == k)]
            u, s, vh = np.linalg.svd(raised, full_matrices=False)
            polar = (u*(s > 1e-10)) @ vh
            overlap = sum(probes[l, j].T @ probes[k, j]
                          for j in range(a % 2, a+1, 2)
                          if (k, j) in probes and (l, j) in probes)
            np.testing.assert_allclose(overlap, polar, atol=1e-12)
