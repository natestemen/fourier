"""Check the mask tail, two-row availability, and covariance after polar cleanup."""
from fractions import Fraction
from math import factorial
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
from square_mask import (content_ratio, fit, gram, polar, restricted_ratio,  # noqa: E402
                         symmetry_error, toy, two_row_multiplicity)
from streaming_induction import partitions  # noqa: E402


@pytest.mark.parametrize("side",range(2,9))
def test_partial_trace_ratio(side):
    n = side**2
    for h in range(1,min(n,12)+1):
        bound = Fraction(n**h*factorial(n-h),factorial(h)*factorial(n))
        for p in partitions(h):
            part = tuple(p)
            assert restricted_ratio(side,part) == content_ratio(side,part)
            assert 0 <= content_ratio(side,part) <= bound


@pytest.mark.parametrize("side",range(2,26,2))
def test_even_two_row_copies_exist(side):
    for t in range(2,1+side**2//2,2):
        assert two_row_multiplicity(side,t) >= 1


def test_raw_prefix_filters_and_polar_intertwiner():
    src = toy()[0]
    np.testing.assert_allclose(gram(src),np.eye(24),atol=1e-12,rtol=0)
    assert symmetry_error(src)<1e-12
    first = fit(src,1)
    err = np.linalg.eigvalsh(np.eye(24)-gram(first))
    assert err.max()>1e-3
    # This stage uses only the first half of the entangled first pair.
    tail = 2*4**4/factorial(4)**2
    missed = np.zeros((24,24),dtype=complex)
    forward,backward = src,src
    for j in range(1,5):
        loss = np.eye(24)-gram(fit(src,j))
        assert np.linalg.eigvalsh(loss).max() <= tail+1e-12
        missed += loss
        forward = fit(forward,j)
        backward = fit(backward,5-j)
    np.testing.assert_allclose(forward,backward,atol=2e-12,rtol=0)
    assert np.linalg.eigvalsh(missed+gram(forward)-np.eye(24)).min()>=-1e-11
    assert symmetry_error(forward)<2e-12
    unit = polar(forward)
    np.testing.assert_allclose(gram(unit),np.eye(24),atol=2e-12,rtol=0)
    assert symmetry_error(unit)<2e-12


@pytest.mark.parametrize("side,t",[(2,2),(3,2),(3,3),(3,4)])
def test_compressed_incidence_matches_actual_diagonal_action(side,t):
    from square_mask import grouped_bells, compressed_central_sum, h_overlap, complement
    n = side**2
    keys,bells = grouped_bells(side,t)
    _,adjacent = grouped_bells(side,t-1)
    central = compressed_central_sum(side,bells)
    overlap = adjacent.T @ bells
    parts,formula = h_overlap(side,t)
    for j,mu in enumerate(parts):
        a = keys.index(complement(side,mu))
        # Positive coordinate entries fix all line phases.
        np.testing.assert_allclose(np.sort(overlap[:,a]),np.sort(formula[:,j]),
                                   atol=2e-13,rtol=0)
    # The eigenvalue kappa_j = N(N-1)/2-j(N-j+1) is affine in the down Gram.
    eye = np.eye(len(keys))
    np.testing.assert_allclose(central,n*(n-1)/2*eye+t*(n-t+1)*(overlap.T @ overlap-eye),
                                atol=2e-13,rtol=0)


@pytest.mark.parametrize("side,s",[(8,1),(9,1),(10,1),(12,1),(16,1)])
def test_opaque_copy_probability(side,s):
    from square_mask import h_overlap
    t,n = side*s,side**2
    labels,overlap = h_overlap(side,t)
    i = labels.index((side,)*s)
    ratio = (2*side-s)/(side*(n-t+1))
    np.testing.assert_allclose(np.linalg.norm(overlap[:,i])**2,ratio,atol=1e-14)
    squared,vec = np.linalg.eigh(overlap.T @ overlap)
    new = squared<1e-9
    assert new.sum()>=1
    assert squared[~new].min() >= (n-2*t+2)/(t*(n-t+1))-1e-12
    success = np.linalg.norm(vec[i,new])**2
    assert 1-success <= (n-(side-s)**2)/(n-2*t+2)+1e-12
    assert success>=11/16
