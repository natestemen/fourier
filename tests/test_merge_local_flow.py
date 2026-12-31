"""Check the local signed expansion including the two-sided assignment count."""
from itertools import combinations, product

import numpy as np
import pytest
from scipy.linalg import expm

from experiments import merge_flow as mf
from experiments.frame_algebraic import rooks, masks, generators


@pytest.mark.parametrize("k,t", [(2, .4), (3, .23), (4, .09)])
def test_local_operator_formula(k, t):
    up = np.maximum(0, generators(k)[0])
    n = np.array([k-len(y) for y in rooks(k)])
    h, b = mf.hamiltonian(k, t)
    indices = {x: j for j, x in enumerate(rooks(k))}
    moves = np.zeros_like(h)
    for j, x in enumerate(rooks(k)):
        for i, (u, v) in enumerate(x):
            rest = x[:i]+x[i+1:]
            targets, sources = masks(x)
            edges = [(a, v) for a in range(k) if a not in targets]
            edges += [(u, a) for a in range(k) if a not in sources]
            for edge in edges:
                moves[indices[tuple(sorted(rest+(edge,)))], j] += 1.
            for l in range(i):
                z = list(x)
                z[l], z[i] = (z[l][0], v), (u, z[l][1])
                moves[indices[tuple(z)], j] += 1.
    w = np.sqrt(1-t*t*n)[:, None]
    np.testing.assert_allclose(b, up/w-(up/w).T, atol=1e-14)
    approx = np.diag(n-.5*t*t*n*(n+1))+t*(up*w+(up*w).T)+t*t*moves
    np.testing.assert_allclose(h, approx, atol=1e-14)


def boundary_tests(k, y):
    """Supports and degree of each directed transition applicable to y."""
    targets, sources = masks(y)
    a = {u for u in range(k) if u not in targets}
    b = {v+k for v in range(k) if v not in sources}
    edges = [{u, v+k} for u, v in y]
    for u, v in product(a, b):
        for q in range(3):
            for tests in product(b-{v}, repeat=q):
                yield {u, v}.union(tests), 1, 1+2*q
    for u, v in y:
        e = {u, k+v}
        for q in range(3):
            for tests in product(b, repeat=q):
                yield e.union(tests), -1, 1+2*q
        for blank in a | b:
            yield e | {blank}, 0, 2
    for x, z in combinations(edges, 2):
        yield x | z, 0, 2
    for x, z in product(b, repeat=2):
        yield {x, z}, 0, 2


@pytest.mark.parametrize("k", [2, 3])
def test_attaching_to_any_consistent_old_boundary(k):
    maxima = {}
    for y in rooks(k):
        pairs = [{u, k+v} for u, v in y]
        blanks = set(range(2*k)).difference(*pairs)
        parts = pairs+[{v} for v in blanks]
        for support, change, degree in boundary_tests(k, y):
            for choices in product((0, 1), repeat=len(parts)):
                old = set().union(*(p for p, flag in zip(parts, choices) if flag))
                if not old.intersection(support):
                    continue
                extra = support-old
                new_pairs = sum(pair <= extra for pair in pairs)
                increment = len(extra)-new_pairs-change/2
                assert increment <= degree/2
                maxima[degree] = max(maxima.get(degree, -10), increment)
    assert maxima[1] == .5 and maxima[2] == 1


@pytest.mark.parametrize("tau", [-.7, 1., 2.3])
def test_interaction_picture_through_second_degree(tau):
    k = 2
    up = np.maximum(0, generators(k)[0])
    n = np.array([k-len(y) for y in rooks(k)])
    n0 = np.diag(n)
    b0 = up-up.T
    b2 = .5*(n0 @ up-up.T @ n0)
    h2 = mf.hamiltonian(k, .5)[0]
    h2 = 4*(np.where(n[:, None] == n, h2, 0)-n0)

    def comm(a, b):
        return a @ b-b @ a

    def v(s):
        return np.exp(1j*s)*up+np.exp(-1j*s)*up.T

    nodes, weights = np.polynomial.legendre.leggauss(12)
    c1 = np.zeros_like(up, complex)
    c2 = b2+1j*tau*comm(h2, b0)
    for z, weight in zip((nodes+1)/2, weights/2):
        c1 += 1j*tau*weight*comm(v(tau*z), b0)
        for u, uweight in zip((nodes+1)/2, weights/2):
            c2 -= tau**2*weight*uweight*z*comm(v(tau*z), comm(v(tau*z*u), b0))
    err = []
    phase = np.exp(1j*tau*n)
    for t in [.01, .005]:
        h, b = mf.hamiltonian(k, t)
        evo = expm(1j*tau*h)
        approx = phase[:, None]*(b0+t*c1+t*t*c2)*phase.conj()
        err.append(np.linalg.norm(approx-evo @ b @ evo.conj().T, 2))
    assert err[1] < err[0]/7.8 and err[0] < 1e-4


@pytest.mark.parametrize("p,k", [(8, 8), (18, 9), (128, 20), (12**3, 12)])
def test_required_rank_displacement_from_independent_hahn_columns(p, k):
    n = p+k
    q = np.arange(k+1, dtype=float)
    a = (k-q)**2
    b = q*(p-k+q)
    step = np.sqrt(a[:-1]*b[1:])
    radial = np.diag(step, 1)+np.diag(step, -1)-np.diag(a+b)
    _, v = np.linalg.eigh(radial)
    v = v[:, ::-1]
    Q = v.T @ (q[:, None]*v)

    def u(j):
        return -j*(k-j+1)**2/(n-2*j+2)

    for j in range(1, k):
        sq = (j*(n-j+2)*(k-j+1)**2*(p-j+1)**2 /
              ((n-2*j+3)*(n-2*j+2)**2*(n-2*j+1)))
        assert Q[j, j] == pytest.approx(j+u(j)-u(j+1), abs=1e-12)
        assert Q[j-1, j]**2 == pytest.approx(sq, abs=1e-12)
    r = k//2
    far = abs(q-r) >= .2*k**1.5/np.sqrt(p)
    assert np.sum(v[far, r]**2) > .05
