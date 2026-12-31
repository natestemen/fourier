"""Check the signed-child reduction against the unsplit physical generator."""
from itertools import combinations

import numpy as np
import pytest

from experiments import merge_charge as charge
from experiments.pieri_stream import stream_column
from experiments.streaming_induction import partitions, tableaux


@pytest.mark.parametrize("n,k,g", [(1, 1, .2), (1, 2, .24), (2, 2, .25), (3, 1, .21)])
@pytest.mark.parametrize("sign", [1, -1])
def test_signed_child(n, k, g, sign):
    physical = charge.scatter(n, k, g)
    for part in partitions(n):
        shape = tuple(part)
        formula = charge.compressed(shape, k, sign, g)
        for right in range(len(tableaux(shape))):
            v = charge.split_vectors(shape, k, sign, right)
            np.testing.assert_allclose(v.T @ v, np.eye(len(formula)), atol=3.e-14)
            np.testing.assert_allclose(physical @ v, v @ formula, atol=2.e-8, rtol=0.)


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("m", range(2,9))
def test_subsequence_scan_and_sign(m, sign):
    forward = charge.increasing_strip if sign > 0 else charge.decreasing_strip
    inverse = charge.reverse_strip if sign > 0 else charge.reverse_decreasing
    for a in range(1,m):
        for part in partitions(a):
            shape = tuple(part)
            for p in tableaux(shape):
                for subset in combinations(range(1,m+1),m-a):
                    t = forward(p, subset)
                    assert inverse(shape,t) == (subset,p)
                    if m <= 6:
                        mu = tuple(t.count(r) for r in range(1, max(t)+1))
                        trial = stream_column(p, subset, sign, -12.)
                        phase = (-1)**(sum(t)-m-sum(p)+a)
                        assert abs(trial[mu,t]-phase) < 1.e-7
