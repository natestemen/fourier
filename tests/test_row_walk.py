"""Exact sector weights, independent colored-tensor checks and link budgets."""
from fractions import Fraction
from itertools import combinations
from math import asin, comb, exp, pi, sin, sqrt

import pytest

from experiments.row_walk import (
    clipped_transfer, eigenvalue, fidelity, law, rising, schedule, squared_link,
)
from experiments.triangular_gauge import add, determinant, norm2, odd


def apply_y(v, d):
    z = {}
    for j in range(1, d+1):
        z = add(z, odd(odd(v, 0, j), j, 0))
    return z


def subset(v, sites):
    for j in reversed(sites):
        v = odd(v, 0, j)
    return v


@pytest.mark.parametrize("d,w", [(1, 2), (1, 5), (2, 3)])
def test_sector_projectors_and_link_adjoints_in_explicit_colors(d, w):
    start = add(determinant(d+1, w), determinant(d+1, w, 1), 1j)
    weights = law(d, w)
    for r, mass in enumerate(weights):
        # Lagrange project onto sector r, retaining an integer common scale.
        v, scale = start, 1
        lam = eigenvalue(d, w, r)
        for i in range(d+1):
            if i != r:
                node = eigenvalue(d, w, i)
                v = add(apply_y(v, d), v, -node)
                scale *= lam-node
        assert norm2(v)/norm2(start) == pytest.approx(float(mass)*scale**2)
        assert not add(apply_y(v, d), v, -lam)
        for k in range(d+1):
            for sites in combinations(range(1, d+1), k):
                z = subset(v, sites)
                assert bool(z) == (r >= k)
                assert norm2(z)/(norm2(start)*scale**2) == pytest.approx(
                    float(law(d, w, k)[r])*rising(w, k))
                nxt = {}
                for j in range(1, d+1):
                    if j not in sites:
                        phase = (-1)**sum(i < j for i in sites)
                        ext = subset(v, tuple(sorted((*sites, j))))
                        nxt = add(nxt, odd(ext, j, 0), phase)
                assert not add(nxt, z, eigenvalue(d, w, k)-lam)


@pytest.mark.parametrize("d,w", [(1, 2), (2, 3), (3, 7), (8, 9), (12, 41), (35, 36)])
def test_tilt_and_moments(d, w):
    p = law(d, w)
    assert p[-1] == Fraction(rising(w, d), rising(2*w, d))
    assert all(x > 0 for x in p)
    for k in range(d+1):
        q = law(d, w, k)
        assert sum(q) == 1
        assert sum(x*comb(r, k)*rising(2*w-d+r, k) for r, x in enumerate(p)) == (
            comb(d, k)*rising(w, k))
        mu = w*(d+k)
        assert sum(x*eigenvalue(d, w, r) for r, x in enumerate(q)) == mu
        assert sum(x*(eigenvalue(d, w, r)-mu)**2 for r, x in enumerate(q)) == (
            w*(d-k)*(w+k))
        if k < d:
            assert law(d, w, k+1) == [
                x*(eigenvalue(d, w, r)-eigenvalue(d, w, k))/((d-k)*(w+k))
                for r, x in enumerate(q)
            ]
        f = fidelity(d, w, k)
        assert f >= exp(-k*k/(2*d))-1e-14
        assert 2*(1-f) >= k*k/(4*d+k*k)-1e-14


@pytest.mark.parametrize("d,w", [(2, 3), (5, 7), (16, 100), (25, 26)])
def test_normalized_transfer_and_affordable_amplification(d, w):
    for k in range(d):
        spectrum = [squared_link(d, w, k, r) for r in range(k, d+1)]
        assert spectrum[0] == 0 and spectrum[-1] == 1
        assert all(b-a >= Fraction(1, 3*d) for a, b in zip(spectrum, spectrum[1:]))
    for target in range(1, d+1):
        rounds = schedule(d, w, target)
        assert sum(2*t+1 for t in rounds) <= 7*sqrt(d*target)
        for r in range(target, d+1):
            for k, t in enumerate(rounds):
                amplitude = sqrt(squared_link(d, w, k, r))
                flag = sin(pi/(4*t+2))/amplitude
                assert 0 < flag <= 1+1e-14
                assert sin((2*t+1)*asin(flag*amplitude)) == pytest.approx(1)


def test_clipping_accepts_short_batches_only():
    good, err = clipped_transfer(100, 101, 2, cap=2)
    assert good > 0.249 and err < 1e-5
    good, err = clipped_transfer(100, 101, 75, cap=2)
    assert good < 1e-3 and err > 1
