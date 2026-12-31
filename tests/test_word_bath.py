"""Finite checks of the normalization and mean transfer on entire subspaces."""

from math import comb

import numpy as np
import pytest

from experiments.word_bath import fraction_spectrum, normalized_spectrum, raising


@pytest.mark.parametrize("arms", [(0, 0), (2, 1), (0, 5)])
def test_odd_generators_and_metric(arms):
    ops = raising(*arms)
    for r in range(1, 5):
        dim = (arms[0]+1)*(arms[1]+1)*comb(4, r)
        assert ops[r].shape[2] == dim
        if r > 1:
            for i in range(4):
                for j in range(4):
                    np.testing.assert_allclose(
                        ops[r-1][i] @ ops[r][j] + ops[r-1][j] @ ops[r][i],
                        0, atol=2e-12,
                    )
        vals = normalized_spectrum(ops, r)
        assert vals.min() >= .75 and vals.max() <= 1.25
        if r == 1:
            np.testing.assert_allclose(vals, 1, atol=1e-12)


@pytest.mark.parametrize("arms", [(0, 0), (2, 1), (0, 5)])
def test_transfer_on_all_degrees(arms):
    ops = raising(*arms)
    for r in range(1, 5):
        vals = fraction_spectrum(ops, r)
        assert vals.min() >= .25 - np.sqrt(2)/16
        assert vals.max() <= 1


def test_single_frequency_limit_and_nonscalar_higher_degree():
    ops = raising(0, 0)
    angle = 8*np.sqrt(66/32)
    expected = .5 - np.sin(2*angle)/(4*angle)
    np.testing.assert_allclose(fraction_spectrum(ops, 1), expected, atol=1e-12)
    vals = normalized_spectrum(ops, 2)
    np.testing.assert_allclose(vals[:3], 67/68, atol=1e-12)
    np.testing.assert_allclose(vals[3:], 65/64, atol=1e-12)
