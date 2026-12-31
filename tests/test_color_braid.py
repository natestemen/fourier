"""A balanced four-site witness in multiplicity and Fock coordinates."""

import numpy as np
import pytest

from experiments.color_braid import first_site_traces, star_test, trace_gap


def test_first_site_distribution_direct_kernel():
    np.testing.assert_allclose(first_site_traces(), [0., 4/5, 6/5, 0., 0.],
                               rtol=0, atol=2e-13)


@pytest.mark.parametrize('seed', [None, 0, 1, 3, 4, 8, 11, 17])
def test_star_has_too_much_single_occupancy(seed):
    first, through, final, a = star_test(seed)
    np.testing.assert_allclose(through, 4/5+(4/5-a.real)/14, rtol=0, atol=2e-14)
    np.testing.assert_allclose(final, first, rtol=0, atol=2e-14)
    assert first >= through-2e-14
    assert through >= 4/5+trace_gap()-2e-14
    assert trace_gap() > .0018
    if seed is None:
        np.testing.assert_allclose(final, 4/5+trace_gap(), rtol=0, atol=2e-14)
