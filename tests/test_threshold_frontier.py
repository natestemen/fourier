"""Compare reduced shape predictions with actual matching columns."""
from itertools import product
from math import comb
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
from threshold_frontier import (  # noqa: E402
    durfee, pieri, prefix_law, projected_law, threshold_block, transcript_vectors,
)
from threshold_geometry import labels  # noqa: E402


@pytest.mark.parametrize("n", range(1, 5))
def test_every_small_transcript(n):
    for d in [1, 2, 4]:
        expected = prefix_law(n, d)
        for v in transcript_vectors(n, d).values():
            assert np.linalg.norm(v) == pytest.approx(1)
            measured = projected_law(n, v)
            for s in measured.keys() | expected.keys():
                assert abs(float(expected.get(s, 0))-measured.get(s, 0)) < 3e-14
            assert all(abs(x) < 2e-14 for (s, _), x in zip(labels(n), v, strict=True)
                       if len(s) > 2*d)


@pytest.mark.parametrize("n,d", [(8, 2), (11, 4), (14, 4), (16, 4), (16, 8), (12, 12)])
def test_pieri_and_contingency_bounds(n, d):
    law = prefix_law(n, d)
    assert sum(law.values()) == 1
    assert all(len(s) <= d for s in law)
    assert all(durfee(s) <= min(d, int(n**.5)) for s in law)
    hist = [len(range(i, n, d)) for i in range(d)]
    assert sum(x*x for x in pieri(hist).values()) <= comb(n+d*d-1, n)
    if n == d*d:
        assert any(durfee(s) == d and p > 0 for s, p in law.items())


@pytest.mark.parametrize("k", [2, 3, 4])
def test_actual_comparison_maps_every_hook_to_the_doubled_hook(k):
    shapes = [s for s, _ in labels(k)]
    for z in range(1, k//2+1):
        b = threshold_block(k, z)
        np.testing.assert_allclose(b @ b, b, atol=2e-14)
        for a, c in product(range(4), repeat=2):
            source = [i for i, s in enumerate(shapes) if len(s) <= a or s[a] <= c]
            forbidden = [i for i, s in enumerate(shapes) if len(s) > 2*a and s[2*a] > 2*c]
            np.testing.assert_allclose(b[np.ix_(forbidden, source)], 0, atol=2e-14)


@pytest.mark.parametrize("n,m", [(2, 2), (3, 2), (4, 4), (5, 2), (6, 2)])
def test_transposition_compression_and_leakage(n, m):
    from collections import Counter
    from itertools import combinations, permutations
    from threshold_geometry import crossing

    group = list(permutations(range(n)))
    suffix = tuple((i, i+1) for i in range(2*n, 2*(n+m), 2))
    active = {crossing(pi)+suffix: pi for pi in group}
    outside = Counter()
    for initial, pi in active.items():
        compressed = Counter()
        for a, b in combinations(range(2*(n+m)), 2):
            def swap(x):
                return b if x == a else a if x == b else x
            updated = tuple(sorted(tuple(sorted((swap(i), swap(j)))) for i, j in initial))
            if updated in active:
                compressed[active[updated]] += 1
            else:
                outside[updated] += 1
        expected = Counter({pi: n+m})
        for i, j in combinations(range(n), 2):
            tau = list(pi)
            tau[i], tau[j] = tau[j], tau[i]
            expected[tuple(tau)] += 2
        assert compressed == expected
    assert max(outside.values()) <= 4
