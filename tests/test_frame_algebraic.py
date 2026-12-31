"""Check the complete partial-matching transform and its dilute expansion."""
from math import factorial, prod

import numpy as np
import pytest

from experiments.frame_algebraic import (
    corrected_change, direct_change, falling, generators, raw_lift, rooks,
)
from experiments.streaming_induction import partitions
from experiments.strip_lift import tableaux


@pytest.mark.parametrize("m,k", [(0, 3), (0, 4), (1, 3), (2, 3),
                                 (1, 1), (3, 2), (3, 3), (4, 3)])
def test_mask_shuffle_matches_all_young_blocks(m, k):
    target = direct_change(m, k)
    np.testing.assert_allclose(target @ target.T, np.eye(len(target)), atol=2e-13)
    np.testing.assert_allclose(corrected_change(m, k), target, atol=2e-13)


@pytest.mark.parametrize("m,k", [(2, 2), (3, 3), (16, 4)])
def test_top_extension_gram(m, k):
    lift = raw_lift(m, k)[:, -factorial(k):]
    expected = []
    for shape in map(tuple, partitions(k)):
        inv_p = prod(1+sum(x > j for x in shape)/(m-j) for j in range(shape[0]))
        expected += [inv_p]*len(tableaux(shape))**2
    np.testing.assert_allclose(np.linalg.eigvalsh(lift.T @ lift), sorted(expected))
    assert np.isclose(max(expected), sum(falling(k, s)/falling(m, s)
                                         for s in range(k+1)))


def test_signed_dilute_generators():
    k, m = 3, 10**8
    a, b = generators(k)
    approx = np.eye(len(rooks(k)))+a/np.sqrt(m)+(a @ a/2+b)/m
    np.testing.assert_allclose(corrected_change(m, k), approx, atol=3e-11, rtol=0)


@pytest.mark.parametrize("m,k", [(3, 3), (4, 4), (16, 4), (4096, 4)])
def test_absolute_rank_gain(m, k):
    from math import comb

    labels = rooks(k)
    r = (k+1)//2
    h = k-r
    cols = [i for i, x in enumerate(labels) if len(x) == r]
    keeps = np.array([[set(labels[i]) <= set(y) for i in cols] for y in labels])
    retained = keeps * raw_lift(m, k)[:, cols]
    gain = np.sum(retained.sum(axis=1)**2)/len(cols)
    expected = sum(comb(h, a)*comb(m, h-a)*comb(r+a, a)
                   for a in range(h+1))/comb(m+h, h)
    np.testing.assert_allclose(gain, expected, atol=1e-13)
    assert gain >= max(1+r*h*h/(m+h), 2**(h*h/(m+h)))-1e-13
