"""Small cross-checks of the masks, two-color spin and one-name transfer."""
from math import comb

import numpy as np
import pytest

from experiments import merge_peel as mp, square_recoupling as sr


@pytest.mark.parametrize('shape,left,right', [
    ((3,2,1),(2,1),(2,1)), ((4,1,1),(2,1),(2,1)),
    ((4,2),(2,1),(2,1)), ((4,2),(3,),(3,)),
    ((5,2),(3,1),(2,1)), ((5,2,1),(3,1),(3,1))])
def test_normalized_polar_on_complete_carriers(shape,left,right):
    gram, lhs, rhs, overlap = mp.overlap(shape,left,right)
    np.testing.assert_allclose(gram, np.eye(len(gram)), atol=2e-12)
    np.testing.assert_allclose(lhs,rhs,atol=2e-12)
    assert np.linalg.eigvalsh(overlap)[0] >= .5-1e-12
    if shape == (3,2,1):
        np.testing.assert_allclose(np.linalg.eigvalsh(overlap), [.5]*4+[5/6]*4)


@pytest.mark.parametrize('b,red,q', [(5,2,0), (6,3,1), (7,4,2), (8,5,3)])
def test_color_spin_and_all_signs(b,red,q):
    for j in range(q+1):
        direct, folded = mp.color_map(b,red,q,j)
        np.testing.assert_allclose(direct,folded,atol=1e-12)


@pytest.mark.parametrize('n,h', [(4,2), (5,2), (6,3), (7,4)])
def test_all_eigenvalues_of_one_name_erasure(n,h):
    expected = []
    for delta in sr.shapes(n):
        d = delta[0]-h
        for nu in sr.shapes(n-h):
            if not sr.subduction(nu,(h,),delta):
                continue
            value = d*delta[0]-d*(d-1)//2-mp.content(nu)+mp.content(delta[1:])
            expected.extend([value]*(sr.dim(delta)*sr.dim(nu)))
    actual = np.linalg.eigvalsh(mp.free_erase(n,h))
    np.testing.assert_allclose(actual, sorted(expected), atol=1e-11)


@pytest.mark.parametrize('l,r,d', [(2,2,1),(3,2,2),(4,3,1),(3,3,2)])
def test_missing_color_projection_ratio(l,r,d):
    b = l+r
    shape = (b-d+1,d)
    def sym(s):
        return mp.project(mp.exchange(shape,s),comb(len(s),2))
    p = sym(range(l)) @ sym(range(l,b))
    u = mp.exchange(shape,range(b))
    high = p @ mp.project(u,mp.content((b-d,d)))
    low = p @ mp.project(u,mp.content((b-d+1,d-1)))
    enlarged = sym((*range(l),b))
    assert np.trace(high) == pytest.approx(1)
    assert np.trace(low) == pytest.approx(1)
    ratio = np.trace(low @ enlarged)/np.trace(high @ enlarged)
    assert ratio == pytest.approx(d*(r+1-d)/((b-d+2)*(l+1-d)))


@pytest.mark.parametrize('lam,a,b', [
    ((1,),(2,1),(2,1)), ((1,),(3,),(2,1)), ((1,),(3,),(3,)),
    ((2,),(3,1),(4,)), ((2,),(2,2),(3,1)),
    ((1,1),(2,1,1),(3,1)), ((1,1),(3,1),(3,1))])
def test_two_sided_padding_and_overlap(lam,a,b):
    k = sum(a)
    words1,x = mp.padded_carrier(lam,a,b,k)
    words2,y = mp.padded_carrier(lam,a,b,k+2)
    ids = [words2.index(v) for v in words1]
    gx = mp.padding_scale(lam,a,k)*mp.padding_scale(lam,b,k)
    gy = mp.padding_scale(lam,a,k+2)*mp.padding_scale(lam,b,k+2)
    assert np.vdot(x,x) == pytest.approx(gx)
    assert np.vdot(y,y) == pytest.approx(gy)
    assert np.vdot(x,y[np.ix_(ids,ids)]) == pytest.approx(gx)
