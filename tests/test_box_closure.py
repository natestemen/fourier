"""Intertwiners, injectivity, and residue normalization of the box closures."""
from math import sqrt
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from box_closure import (compare_residue, input_lift, one_marked, paired_fields,
                         polar_isometry, residual_lift)  # noqa: E402


@pytest.mark.parametrize("r,p", [(1,2), (2,1), (3,1)])
def test_independent_specht_closure_and_its_polar(r,p):
    k, middle, f, g = one_marked(r,p)
    np.testing.assert_allclose(middle @ f, g @ k, atol=2e-13)
    a,b = polar_isometry(f), polar_isometry(g)
    np.testing.assert_allclose(b.T @ middle @ a, k, atol=2e-13)
    # Include the orthogonal complement of the successful decoder.
    np.testing.assert_allclose(middle @ a, b @ k, atol=2e-13)


@pytest.mark.parametrize("p", [1,2,3,4,5])
def test_both_marked_pairings_span_every_radial_entry(p):
    z = np.linspace(.13,.89,p)
    basis = paired_fields(z)
    assert np.linalg.matrix_rank(basis[:p*p]) == p*p
    assert np.linalg.matrix_rank(basis) == 2*p*p-p
    if p > 1:
        # At repeated radial coordinates generic-point separation fails.
        assert np.linalg.matrix_rank(paired_fields(np.full(p,.25))) < 2*p*p-p


@pytest.mark.parametrize("r,p", [(2,1), (1,2), (2,2), (3,3), (2,4)])
def test_residue_isometry_and_comparison_to_strip_lift(r,p):
    _, _, raw, radial = residual_lift(r,p)
    np.testing.assert_allclose(raw.T @ raw, np.eye(raw.shape[1]), atol=1e-13)
    s = np.linalg.svd(radial,compute_uv=False)
    assert 0 < s[-1] <= s[0] <= 1+1e-13
    for z in (np.linspace(.14,.78,p), np.linspace(.92,.18,p)**2):
        assert compare_residue(r,p,z) < 3e-13


def test_auxiliary_reweighting_condition_witness():
    p = 4
    _, _, f = input_lift(p,p)
    d = sqrt(3/(4*p))*(4/3)**p
    for w in (np.eye(p), np.diag([.01,1,.1,.1]),
              np.random.default_rng(17).normal(size=(p,p))):
        a = np.kron(np.eye(f.shape[0]//p),w) @ f
        cols = np.linalg.norm(a,axis=0)
        assert cols.max() / cols.min() >= d
    _, _, _, residual = residual_lift(p,p)
    assert np.linalg.cond(f) > 20
    assert np.linalg.cond(residual) < 2


def test_spectator_determinant_bound_and_leading_minors():
    from math import comb, factorial
    from fractions import Fraction
    for n in range(1,12):
        for t in (0, Fraction(1,5), Fraction(1,2), 1, 3):
            d, last = 1,0
            for k in range(1,n+1):
                diag = k*(k+1)+(n+1)*t+(n+1-k)*(n+2-k)*t*t
                d, last = diag*d-t*t*(k-1)**2*(n+1-k)**2*last,d
                even = sum(Fraction(k+1-j,n+1-j)*(n+1)*comb(n,j)**2*t**(2*j)
                           for j in range(k+1))
                odd = sum(Fraction(k-j,n-j)*(n+1)*comb(n,j)*comb(n,j+1)*t**(2*j+1)
                          for j in range(k))
                assert d == (even+odd)*factorial(k)**2
            g = factorial(n)**2*sum(comb(n,j)**2*t**(2*j) for j in range(n+1))
            assert g <= d <= 2*(n+1)*g


def test_four_edge_triangular_update():
    rng = np.random.default_rng(2026)
    for _ in range(20):
        def gaussian():
            return rng.normal(size=4)+1j*rng.normal(size=4)
        a,b,c,d = gaussian()
        x,y,z,w = gaussian()
        alpha,beta,gamma,delta = gaussian()
        den = a*c*y*w-b*d*x*z
        v1 = (-a*b*z*delta+b*d*z*alpha+a*b*w*gamma-a*c*w*beta)/den
        v4 = (-a*c*y*delta+c*d*y*alpha+b*d*x*gamma-c*d*x*beta)/den
        v2 = (-b*z*x*delta+c*y*w*alpha+b*w*x*gamma-c*w*x*beta)/den
        v3 = (y*v1+beta)/b
        np.testing.assert_allclose([x*v1+alpha,y*v1+beta,z*v4+gamma,w*v4+delta],
                                   [a*v2,b*v3,c*v3,d*v2],atol=1e-12)
