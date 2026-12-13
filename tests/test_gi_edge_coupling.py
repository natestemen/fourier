from fractions import Fraction
from math import factorial
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from gi_edge_coupling import (coupled_bias, crossing_contraction, crossing_means,
                              literal_masks, literal_tree, narrow_budget,
                              narrow_crossing_retained_mean, narrow_spectrum,
                              schur_reference, tree_bias)


@pytest.mark.parametrize("m,t", [(2,2), (3,2), (3,3), (4,2), (4,3), (4,5)])
def test_actual_matched_and_unmatched_children(m,t):
    b,w,r,delta = coupled_bias(m,t)
    values = schur_reference(m-1,t)
    assert np.allclose(values[0], [0,0], atol=1e-13)
    assert np.allclose(values[1:], [float(r),float(2*m*delta)], atol=1e-12)
    assert abs(r-b*(1-w)**t) <= b*(1-w)*w**(t-1)


def test_literal_joint_observable():
    assert np.allclose(schur_reference(2,2,literal=True), schur_reference(2,2), atol=1e-13)


@pytest.mark.parametrize("m", range(3,9))
def test_genuine_gain_over_the_two_leaf_signs(m):
    b,w,r,delta = coupled_bias(m,2)
    assert r > 0
    assert b*(2-w)/(2*m) < delta <= Fraction(3, 2*m)*b


def test_root_does_not_always_help_odd_numbers_of_copies():
    b,w,r,delta = coupled_bias(3,3)
    assert r == 0
    assert delta == b*(1+(1-w)+(1-w)**2)/6


@pytest.mark.parametrize("n,t", [(0,2), (12,2), (4,1), (3,100), (True,2)])
def test_guards(n,t):
    with pytest.raises(ValueError):
        coupled_bias(n,t)
    with pytest.raises(ValueError):
        schur_reference(3,2,literal=True)


@pytest.mark.parametrize("m,t", [(2,3), (3,1), (3,2), (3,3), (4,1)])
def test_actual_sequential_measurements_vs_character_tree(m,t):
    bias,fail = tree_bias(m,t)
    observed = literal_tree(m,t)
    assert observed[0] == pytest.approx([0,float(fail)], abs=1e-12)
    assert np.allclose(observed[1:], [float(bias),float(fail)], atol=1e-12)


@pytest.mark.parametrize("m,t", [(4,2), (4,5), (5,3), (6,8), (7,3), (8,4)])
def test_tree_resource_envelope(m,t):
    b,w,_,twocopy = coupled_bias(m,2)
    score, fail = tree_bias(m,t)
    r = 2*t-1
    assert r*b*(1-(r-1)*w/2) <= 2*m*score <= r*b
    assert max(0,1-r*w) <= fail <= 1
    if t == 2:
        assert score == twocopy


@pytest.mark.parametrize("m", [2,3,4])
def test_crossing_masks_match_actual_sequential_words(m):
    b,w,kappa,second = crossing_means(m)
    actual = crossing_contraction(m)
    assert actual[0] == pytest.approx(0,abs=1e-12)
    assert np.allclose(actual[1:],float(second),atol=1e-12)
    assert w*w <= kappa <= w
    assert b*(1-4*w) <= second <= b
    if m == 4:
        assert (b, w, kappa, second) == (Fraction(5,18),Fraction(1,2),
                                         Fraction(17,54),Fraction(85,972))
        assert second < b*(1-w)


def test_all_masks_and_orders_by_literal_measurement():
    m,t = 3,3
    b,w,_,_ = crossing_means(m)
    masks = [3,6,5,1,2,4,7]
    for seq in (masks[:2],masks,list(reversed(masks))):
        r = len(seq)
        result = literal_masks(m,t,seq)
        assert abs(result[0,0]) < 1e-12
        assert np.allclose(result[1:,0],result[1,0])
        assert float(r*b*(1-2*(r-1)*w))-1e-12 <= 2*m*result[1,0] <= float(r*b)+1e-12
        if r == 2:
            assert 2*m*result[1,0] == pytest.approx(float(b+crossing_means(m)[3]))


@pytest.mark.parametrize("seq", [[0],[2],[1,1],[True]])
def test_literal_mask_guards(seq):
    with pytest.raises(ValueError):
        literal_masks(3,1,seq)


@pytest.mark.parametrize("m", [3,4])
def test_retained_filter_and_discarded_norm_against_actual_group(m):
    error,gap,rank = narrow_spectrum(m)
    order = factorial(m-1)
    w = Fraction(2,order**2)
    assert error < 1e-12
    assert gap <= 0.5+1e-12
    assert rank == pytest.approx(float(w),abs=1e-12)
    actual = crossing_contraction(m,narrow=True)
    # For the thin filter p(a,a)=2/N², so kappa=N*(2/N²)^2.
    expect = w*(1-2*w+order*w**2)
    assert abs(actual[0]) < 1e-12
    assert np.allclose(actual[1:],float(expect),atol=1e-12)
    truncated_source = narrow_crossing_retained_mean(m)
    assert truncated_source >= float(w*(1-4*w))-1e-12
    assert abs(actual[1]-truncated_source) <= gap*rank+1e-12
    if m == 4:
        # Leakage really is nonzero; discarding the complementary source
        # instead of bounding it would get even these two-mask results wrong.
        assert actual[1]-truncated_source == pytest.approx(1/2916,abs=1e-12)


@pytest.mark.parametrize("m", [5,6,8,13,32])
def test_narrow_filter_budget_and_edge_guarantee(m):
    r,t,delta = narrow_budget(m)
    assert r*16 == factorial(m-1)**2
    assert 2**(t-1)-1 < r <= 2**t-1
    assert delta >= Fraction(1,64*m)
    if m == 5:
        assert (r,t,delta) == (36,6,Fraction(37,11520))
