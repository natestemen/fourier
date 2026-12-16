"""Verify matching amplitudes and the full bipartite orbit reduction."""
from itertools import permutations, product
from math import factorial, sqrt
from pathlib import Path
from random import Random
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
from threshold_geometry import (  # noqa: E402
    action, bit_phase, crossing, extend, labels, masks, matching_basis, relabel,
    seed, threshold_parity,
)


@pytest.mark.parametrize("k", range(1, 5))
def test_matching_young_basis(k):
    ms, q = matching_basis(k)
    assert len(set(ms)) == len(ms) == factorial(2*k)//(2**k*factorial(k))
    assert q.shape == (len(ms), len(ms))
    np.testing.assert_allclose(q.T @ q, np.eye(len(ms)), atol=2e-14)
    np.testing.assert_allclose(extend(k-1).T @ extend(k-1), np.eye(len(labels(k-1))),
                               atol=2e-14)
    for i, (s, t) in enumerate(labels(k)):
        assert all(x % 2 == 0 for x in s)
        if t[::2] == t[1::2]:
            assert q[i, 0] > 0
        else:
            assert q[i, 0] == 0
    idx = {m: j for j, m in enumerate(ms)}
    for a in range(2*k-1):
        want = q[:, [idx[relabel(m, a)] for m in ms]]
        np.testing.assert_allclose(action(k, a) @ q, want, atol=2e-14)


@pytest.mark.parametrize("n", range(1, 5))
def test_uniform_crossing_state_and_one_sided_action(n):
    ms, q = matching_basis(n)
    group = list(permutations(range(n)))
    cols = q[:, [ms.index(crossing(pi)) for pi in group]]
    np.testing.assert_allclose(seed(n), cols.sum(axis=1)/sqrt(len(group)), atol=1e-14)
    u = np.zeros((len(ms), len(group), len(group)))
    for i, pi in enumerate(group):
        for j, g in enumerate(group):
            r = tuple(pi.index(b) for b in g)
            u[:, group.index(r), j] += cols[:, i]/sqrt(len(group))
    flat = u.reshape(-1, len(group))
    np.testing.assert_allclose(flat.T @ flat, np.eye(len(group)), atol=2e-14)
    for a in range(n-1):
        moved = [group.index(tuple(x+(x == a)-(x == a+1) for x in g)) for g in group]
        np.testing.assert_allclose((action(n, a) @ u.reshape(len(ms), -1)).reshape(u.shape),
                                   u[:, :, moved], atol=2e-14)


@pytest.mark.parametrize("n", [2, 6, 10])
def test_nine_comparisons_for_all_walsh_addresses(n):
    pi = tuple(Random(n).sample(range(n), n))
    for x in product(range(2), repeat=n):
        np.testing.assert_array_equal(np.bitwise_xor.reduce(masks(x)), x)
        for bit in range((n-1).bit_length()):
            y = tuple((j >> bit) & 1 for j in range(n))
            assert bit_phase(pi, x, y) == sum(x[j]*y[i] for i, j in enumerate(pi)) % 2


@pytest.mark.parametrize("n,m", [(6, 2), (10, 6), (18, 10), (22, 22)])
def test_short_pad_reconstructs_central_hypergeometric_range(n, m):
    half = n//2
    x = [1]*half+[0]*half
    for b in range(half+1):
        y = [1]*b+[0]*(half-b)+[1]*(half-b)+[0]*b
        if abs(4*b-n) <= m:
            assert threshold_parity(tuple(range(n)), x, y, m) == b % 2
