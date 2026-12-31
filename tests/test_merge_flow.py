"""Signed spectral flow for every rank of the partial matching space."""
from itertools import permutations
from math import comb, sqrt, factorial

import numpy as np
import pytest
from scipy.linalg import polar

from experiments import frame_algebraic as fa, merge_flow as mf
from experiments import square_recoupling as sr, merge_telescope as mt


@pytest.mark.parametrize("p,k", [(2, 2), (3, 2), (3, 3), (4, 3)])
def test_total_generator_from_physical_orbit_counts(p, k):
    idx = {x: j for j, x in enumerate(fa.rooks(k))}
    def code(w):
        return idx[tuple(sorted((v-p, j) for j, v in enumerate(w[p:]) if v >= p))]

    vol = np.array([factorial(p)*fa.falling(p, k-len(x)) for x in idx])
    raw = np.zeros((len(idx),)*2)
    for w in permutations(range(p+k)):
        src = code(w)
        for i in range(p, p+k):
            for j in range(i):
                v = list(w)
                v[i], v[j] = v[j], v[i]
                raw[code(v), src] += 1
    h, _ = mf.hamiltonian(k, p**(-.5))
    np.testing.assert_allclose(raw/np.sqrt(np.outer(vol, vol))/p, h, atol=1e-13)


@pytest.mark.parametrize("p,k", [(1, 1), (2, 2), (3, 3), (3, 2), (4, 4)])
def test_column_growth_rule_on_all_separated_orderings(p, k):
    for w in permutations(range(p+k)):
        if any(a < b for a, b in zip(w[:p-1], w[1:p])):
            continue
        if [a for a in w if a<p] != list(reversed(range(p))):
            continue
        _, src, dst = mt._arrow(w, p, p)
        assert dst.t == tuple(x+1 for x in src.omega)+(1,)*(p+sum(src.eta)-len(src.omega))


@pytest.mark.parametrize("p,k", [(2, 2), (3, 2), (3, 3), (4, 3)])
def test_all_physical_forks_and_relative_copy_signs(p, k):
    u = mf.rank_polar(k, p**(-.5))
    total = 0
    for r in range(k+1):
        for w in sr.shapes(r):
            signs = {}
            for a, b, src, dst in mf.frames(p, k, w):
                x = u @ src
                z = np.sign(np.vdot(dst, x))
                np.testing.assert_allclose(x, z*dst, atol=4e-13)
                signs[a, b] = (-1)**(k-r)*z
                total += len(src.T)
            base = next(iter(signs))[0]
            assert all(v == signs[a, base]*signs[b, base] for (a, b), v in signs.items())
    assert total == len(u)


@pytest.mark.parametrize("p,k", [(2, 2), (3, 3), (4, 4), (8, 3), (16, 4), (64, 4)])
def test_rank_polar_equals_the_harmonic_raw_lift_polar(p, k):
    t = 1/sqrt(p)
    u = mf.rank_polar(k, t)
    np.testing.assert_allclose(u, polar(fa.raw_lift(p, k))[0], atol=2e-12)
    np.testing.assert_allclose(u.T @ u, np.eye(len(u)), atol=2e-12)
    h, _ = mf.hamiltonian(k, t)
    expected = []
    for r in range(k+1):
        for w in sr.shapes(r):
            c = sum(comb(n, 2)-i*n for i, n in enumerate(w))
            e = k-r+(comb(k-r, 2)+c-r)/p
            expected += [e]*(comb(k, r)*sr.dim(w))**2
    np.testing.assert_allclose(np.linalg.eigvalsh(h), sorted(expected), atol=1e-12)


@pytest.mark.parametrize("k,t", [(1, 0.), (2, .23), (3, .382), (4, .31), (4, 0.)])
def test_filtered_generator_including_the_removable_singularity(k, t):
    dt = .0001
    samples = [mf.rank_polar(k, t+j*dt) for j in (-2, -1, 0, 1, 2)]
    du = (samples[0]-8*samples[1]+8*samples[3]-samples[4])/(12*dt)
    generator = mf.flow(k, t)
    np.testing.assert_allclose(du, generator @ samples[2], rtol=0, atol=4e-9)
    np.testing.assert_allclose(generator, -generator.T, atol=1e-12)
    if not t:
        np.testing.assert_allclose(generator, fa.generators(k)[0], atol=1e-12)
