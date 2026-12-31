"""Check the determinant connection, physical factorization and moment cutoff."""
from fractions import Fraction
from math import comb, prod, sqrt

import numpy as np
import pytest
from scipy.linalg import expm

from experiments import merge_product as mp, merge_determinant as md
from experiments import merge_angular as ma, merge_collective as mc
from experiments import square_recoupling as sr


@pytest.mark.parametrize("val", [Fraction(0), Fraction(-3), Fraction(2,3)])
def test_polynomial_cancellation(val):
    for m in range(1,8):
        x = [5, 2, 3, 9, 8, 23, 29][:m]
        assert mp.deformation(x,val) == (-1)**m*prod(val+i for i in range(m))


@pytest.mark.parametrize("a,b", [((4,), (4,)), ((3,1), (3,1)), ((5,3,1), (5,3,1)),
                                  ((4,2,1),(3,2,2)), ((6,4,2,1),(6,3,2,2))])
@pytest.mark.parametrize("s", [.14,.78,1.])
def test_connection_and_factored_generator(a, b, s):
    p = sum(a)/s**2
    u, op = mp.from_incidence(a,b,p)
    np.testing.assert_allclose(mp.connection(a,b,p), op, atol=2e-12)
    np.testing.assert_allclose(mp.transfer(a,b,s), (-2*p/s)*op, atol=2e-11)
    if s == 1:
        labels = md.channels(a,b)
        target = np.array([[md.entry(lam,nu,a,b) for lam in labels] for nu in labels])
        np.testing.assert_allclose(u, target, atol=1e-10)


@pytest.mark.parametrize("k", [2,3,4])
def test_moments_of_free_projectors(k):
    for n in range(1,k+1):
        labels = ma.labels(k,n)
        for r in range(1,n+1):
            # On legal words the masks must agree, as must all untouched letters.
            moment = np.array([[comb(len(set(x) & set(y)),n-r)/k**r
                                if {s for _,s in x} == {s for _,s in y} else 0
                                for x in labels] for y in labels])
            for nu in sr.shapes(n):
                for beta, alpha in ma.margin_pairs(k,nu):
                    total = 0
                    for lam in sr.shapes(n-r):
                        if mp.nested(lam,nu) and (beta,beta) in ma.margin_pairs(k,lam):
                            total += (Fraction(md.dimension(lam),md.dimension(nu))
                                      *mp.split(beta,nu,lam))
                    weight = float(total*mp.falling(n,r)/k**r)
                    if r == 1:
                        c = sum(mp.cells(beta,nu))
                        assert weight == pytest.approx((n+c-comb(k-n,2))/k)
                    v = ma.carrier(k,nu,beta,alpha)
                    np.testing.assert_allclose(moment @ v, weight*v, atol=1e-12)


@pytest.mark.parametrize("k", [2,3])
def test_commutator_from_bounded_time_pulses(k):
    y, _, x = mc.projected(k)
    h = np.array([k-len(v) for v in mc.rooks(k)])
    x = x.imag-np.diag((h*(h-1)/4+k-h)/k)
    rho = .08
    roots = np.polynomial.chebyshev.chebpts1(12)
    samples = [expm(-rho*t*y) @ x @ expm(rho*t*y) for t in roots]
    interp = np.linalg.inv(np.polynomial.chebyshev.chebvander(roots, 11))
    weights = (np.arange(12)*np.sin(np.arange(12)*np.pi/2)) @ interp/rho
    np.testing.assert_allclose(np.einsum("i,ijk->jk", weights, samples), x @ y-y @ x, atol=1e-11)
