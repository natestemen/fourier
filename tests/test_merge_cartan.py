"""Independent Specht and exterior-space checks of the Cartan cut."""
from fractions import Fraction
from itertools import product
from math import comb, sqrt

import numpy as np
import pytest

from experiments import merge_cartan as mc
from experiments.square_recoupling import subduction


@pytest.mark.parametrize("d,w", [(2,3), (3,2), (3,3), (4,2)])
def test_hodge_anchor_including_signed_phase(d,w):
    for shape in mc.box_shapes(d,w):
        actual = mc.hodge_anchor(d,w,shape)
        expected = mc.young_anchor(d,w,shape)
        error = sum(abs(actual.get(s,0)-expected.get(s,0))**2
                    for s in actual.keys() | expected.keys())
        assert error < 1.e-24


@pytest.mark.parametrize("d,w", [(2,2), (2,3), (3,2), (3,3), (4,4), (3,5)])
def test_hook_disintegration_and_marginal_normalization(d,w):
    shapes = tuple(mc.box_shapes(d,w))
    a = (w,)*d
    m = w*d
    for k in shapes:
        lhs = mc.unitary_dim(d,k)*mc.unitary_dim(w,mc.transpose(k))
        rhs = Fraction(comb(m,sum(k))*mc.specht_dim(k)*mc.specht_dim(mc.complement(a,k)),
                       mc.specht_dim(a))
        assert lhs == rhs
    assert sum(mc.prefix_weight(d,w,m,k,e) for k,e in product(shapes,repeat=2)
               if sum(k)+sum(e) == m) == 1
    assert sum(mc.unitary_dim(d,k)**2 for k in mc.box_shapes(d,2*w)) == (
        mc.unitary_dim(2*d,(2*w,)*d))


@pytest.mark.parametrize("d,w", [(2,2), (2,3), (3,2)])
def test_cartan_mask_and_paired_schmidt_spectrum(d,w):
    shapes = tuple(mc.box_shapes(d,w))
    a = (w,)*d
    m = d*w
    masks = 0
    for k,e in product(shapes,repeat=2):
        if sum(k)+sum(e) != m:
            continue
        weight = mc.prefix_weight(d,w,m,k,e)
        dims = np.prod([mc.specht_dim(p) for p in
                        (k,e,mc.complement(a,k),mc.complement(a,e))])
        covered = 0.
        for lam in mc.box_shapes(d,2*w):
            if sum(lam) != m:
                continue
            sv = mc.schmidt_values(d,w,k,e,lam)
            copies = len(subduction(k,e,lam))
            scale = mc.unitary_dim(d,lam)/(mc.unitary_dim(d,k)*mc.unitary_dim(d,e))
            prediction = np.zeros(len(sv))
            prediction[:copies] = sqrt(scale*dims)
            np.testing.assert_allclose(sv,prediction,atol=2.e-13,rtol=0.)
            covered += (sv@sv)/dims
            masks += int(copies > 1)
        multiplicity = comb(m,sum(k))**2
        assert abs(covered-1.) < 1.e-12
        assert (mc.mask_ratio(a,a)*int(dims)*multiplicity/mc.specht_dim((2*w,)*d)
                == weight)
    assert bool(masks) == (d == 3)


def test_every_adaptive_cut_on_opposite_hooks():
    for h,w in product(range(5,14),repeat=2):
        tableau = mc.opposite_hooks(h,w)
        positions = {cell:t for t,cell in enumerate(tableau)}
        assert len(positions) == h*w
        for (i,j),t in positions.items():
            if i:
                assert positions[i-1,j] < t
            if j:
                assert positions[i,j-1] < t
        for t in range(1,h*w):
            first, second = tableau[:t],tableau[t:]
            sizes = [(max(i for i,j in first)+1,max(j for i,j in first)+1),
                     (h-min(i for i,j in second),w-min(j for i,j in second))]
            if (h,w) in sizes:
                continue
            assert max(map(min,sizes)) >= min(h,w)-1
            assert min(map(min,sizes)) >= min(h,w)//2
