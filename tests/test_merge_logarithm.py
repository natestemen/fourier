"""All fixed-size deletion lengths combine into a skew logarithm."""
import numpy as np
import pytest
from scipy.linalg import expm

from experiments import merge_logarithm as ml, merge_product as mp


@pytest.mark.parametrize("a,b", [((4,3,1), (4,3,1)), ((5,3,2,1), (5,4,1,1)),
                                  ((6,4,2,1), (6,3,2,2)), ((6,3,2,1), (5,4,3))])
@pytest.mark.parametrize("s", [.15, .7, 1.])
def test_termination_and_difference_against_qr(a, b, s):
    k = sum(a)
    d, log, correction = ml.split_generator(a, b, s)
    _, derivative = mp.from_incidence(a, b, k/s**2)
    np.testing.assert_allclose(log+correction, -2*k/s**3*derivative, atol=2e-11)
    # The strictly lower degree part, indexed by decreasing rank, has unique sign.
    np.testing.assert_allclose(expm(-s**3/k*np.triu(log, 1)),
                               np.eye(len(d))+s**3/k*d, atol=1e-12)
    assert np.linalg.norm(d, 2) < .9*k


def test_correction_really_needed():
    a = (4,3,1)
    d, log, correction = ml.split_generator(a, a, 1.)
    assert np.linalg.norm(correction, 2) > 1e-5
    assert np.linalg.norm(d.T @ d-d @ d.T, 2) > .1
    d0, log0, correction0 = ml.split_generator(a, a, 0.)
    np.testing.assert_allclose(log0, d0.T-d0, atol=1e-12)
    np.testing.assert_allclose(correction0, 0, atol=1e-12)
