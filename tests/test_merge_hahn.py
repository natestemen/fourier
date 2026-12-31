"""Independent checks of the one-body pulse and compact rectangle circuit."""
from itertools import combinations, permutations

import numpy as np
import pytest

from experiments import merge_hahn as mh
from experiments.merge_fusion import cell
from experiments.frame_geometric import radial


@pytest.mark.parametrize("m,r,s,g", [(2,1,1,.15),(4,1,3,.26),(4,2,2,.17),
                                     (5,2,1,.13),(6,3,4,.29),(7,4,3,.21),
                                     (8,5,4,.24),(8,4,4,.52)])
def test_hecke_pieri_contraction_and_radial_ode(m,r,s,g):
    h = mh.compressed(m,r,s,g)
    np.testing.assert_allclose(h, mh.q_hahn(m,r,s,g), atol=3.e-12)
    np.testing.assert_allclose(h.T@h, np.eye(len(h)), atol=3.e-12)
    expected = mh.connection(m,r,s,g)
    assert np.linalg.norm(mh.formula(m,r,s,g)-expected,2) < 1.e-8
    assert abs(np.linalg.det(expected)-1) < 1.e-8


@pytest.mark.parametrize("m,r,s", [(3,1,2),(4,3,1),(4,2,2)])
def test_actual_permutation_cell(m,r,s):
    g = .21
    alphabet = np.asarray(list(permutations(range(m))))
    hits = (alphabet[:,:r]<s).sum(axis=1)
    basis = np.asarray([hits==i for i in np.unique(hits)],float).T
    basis /= np.linalg.norm(basis,axis=0)
    np.testing.assert_allclose(cell(m,r,s,g) @ basis, basis @ mh.formula(m,r,s,g),
                               atol=1.e-8, rtol=0.)


@pytest.mark.parametrize("params", [(2,2,2,2,2,2),(3,2,3,2,2,2),
                                    (1,1,2,2,3,4),(2,2,3,3,2,3)])
def test_exterior_scattering_and_holes(params):
    g = .16
    p = params[-2]
    hits, center, single = mh.rectangle_data(*params)
    np.testing.assert_allclose(center*(hits[:,None]==hits),
                               np.diag(np.diag(center)),atol=2.e-12)
    target = radial(hits,g*center,high=180.,order=20)
    one = mh.formula(*single,g)
    full = mh.wedge(one,p)
    assert np.linalg.norm(target-full,2) < 2.e-8
    size = len(one)
    signs = np.array([(-1)**sum(x) for x in combinations(range(size),p)])
    dual = mh.wedge(one.conj(),size-p)[::-1,::-1]
    np.testing.assert_allclose(full,signs[:,None]*dual*signs,atol=1.e-11)


def test_truncation_band_and_signed_reversal():
    for m,r,s in [(12,7,5),(20,10,10),(32,18,15)]:
        for g in (.31,.84):
            q = np.exp(-np.pi*g)
            c = np.exp(np.pi/(12*g))
            full = mh.compressed(m,r,s,g)
            for width in (0,1,3,7):
                cut = mh.compressed(m,r,s,g,width)
                bound = 2*c**3*q**(width+1)/(1-q)**2
                assert np.linalg.norm(full-cut,2) < bound + 2.e-12
                off = np.abs(np.subtract.outer(np.arange(len(cut)),np.arange(len(cut))))
                assert not cut[:,::-1][off>width].any()
            assert np.linalg.norm(mh.formula(m,r,s,g)-mh.crystal(m,r,s,g),2) < (
                    4*c**3*q/(1-q)**2 + 2.e-12)


@pytest.mark.parametrize("g", [.09, .25, 1.1])
def test_sparse_oracle_against_dense_stream(g):
    m,r,s = 7,4,5
    reference = mh.q_hahn(m,r,s,g)
    for y, row in enumerate(reference):
        for column, element in enumerate(row):
            actual = mh.band_entry(m,r,s,y,column+2,g,bits=56)
            assert abs(float(actual)-element) < 3.e-12


def test_trillion_letter_sparse_rows():
    # A few entries and direct inner products, never a full matrix at this size.
    m = 10**12
    half = m//2
    c = m//4
    rows = np.array([[float(mh.band_entry(m,half,half,y,c+d,.25,bits=50))
                      for d in range(-26,27)] for y in (c,c+1)])
    np.testing.assert_allclose(rows @ rows.T,np.eye(2),atol=1.e-14,rtol=0.)
    assert abs(rows[0,26] - .6841906563574476) < 1.e-14
    assert mh.band_entry(m,half,half,c,1,.25,bits=50) == 0


@pytest.mark.parametrize("m,r,s,g", [(8, 6, 5, .12), (23, 13, 12, .71), (32, 18, 15, 2.4)])
def test_two_strip_phase_simplification(m, r, s, g):
    from scipy.special import loggamma
    from experiments.merge_charge import strip_phase
    from experiments.frame_geometric import pair_phase

    h = loggamma(1+1j*g*np.arange(m+2)).imag
    f = np.cumsum(h)
    for y in range(min(r, s, m-r, m-s)+1):
        shape = tuple(filter(bool, (m-y, y)))
        strips = np.prod([strip_phase((k,), shape, 1, g)/pair_phase((1,)*k, g)
                          for k in (r,s)])
        angle = (2*f[m-2*y]+h[m-2*y+1]-f[m-y+1]-f[y]
                 -sum(f[k-y] for k in (r, m-r, s, m-s)))
        assert abs(strips*np.exp(-1j*(angle+m*h[1]))-1) < 3.e-12
