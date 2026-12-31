from math import sqrt, prod

import numpy as np
import pytest

from experiments import merge_angular as ma, merge_flow as mf, square_recoupling as sr


@pytest.mark.parametrize("k", [2,3,4])
def test_dual_lift_gram(k):
    z = mf.incidence(k, k**(-.5))
    u = mf.rank_polar(k, k**(-.5))
    ids = [j for j, x in enumerate(mf.rooks(k)) if len(x)==k-1]
    dual = np.vstack([(-1)**l*ma.deletion(k, l) for l in reversed(range(k))])
    dual = np.vstack([dual, np.zeros((len(ma.labels(k,k)), len(ids)))])
    np.testing.assert_allclose(z.T @ dual, np.eye(len(u))[:, ids], atol=1e-12)
    gram = u[:, ids].T @ dual
    for lam in sr.shapes(k-1):
        c = prod((k+1+i)/(k+1+i-r) for i,r in enumerate(lam, 1))
        for a,b in ma.margin_pairs(k,lam):
            f = sqrt(k*c/(k+1)/prod(1-ma.difference(t,lam)[0]/(k+1) for t in (a,b)))
            v = ma.carrier(k,lam,a,b)
            np.testing.assert_allclose(gram @ v, f*v, atol=1e-12)


@pytest.mark.parametrize("k,l", [(2,1),(3,1),(4,1),(4,2),(5,2)])
def test_pieri_deletion(k,l):
    d = ma.deletion(k,l)
    for lam in sr.shapes(k-1):
        for a,b in ma.margin_pairs(k,lam):
            inp = ma.carrier(k,lam,a,b)
            target = np.zeros_like(d @ inp)
            for nu in sr.shapes(k-1-l):
                if ((a,b) in ma.margin_pairs(k,nu)
                    and sr.subduction(nu,(l,),lam)):
                    scale = (l+1)*sqrt(sr.dim(nu)/sr.dim(lam)*ma.pi(a,lam,nu)*ma.pi(b,lam,nu))
                    target += scale * ma.carrier(k,nu,a,b)
            np.testing.assert_allclose(d @ inp, target, atol=1e-12)


@pytest.mark.parametrize("n,l", [(5,2),(6,2),(7,3)])
@pytest.mark.parametrize("sides", [(), (0,), (1,), (0,1)])
def test_buffer(n,l,sides):
    m = n-l
    a = (m/n)/(l/(l+l))
    c = l*(m-1)/(m*(l-1)) if len(sides)==2 else 1
    full = ma.centered_column(n,l,m,sides)
    local = ma.centered_column(n,l,l,sides)
    common = ma.centered_column(n,l,m,sides,common=True)
    for y in set(full)|set(local)|set(common):
        predicted = a**len(sides)*c*local.get(y,0)+(m/n)**2*(1-c)*common.get(y,0)
        assert full.get(y,0) == pytest.approx(predicted, abs=1e-13)
