"""Signed fusion, including inverse accessibility and the causal witness."""
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from pair_induction import pair_sequential  # noqa: E402
from pieri_stream import (  # noqa: E402
    STAR, add_content, direct, fused_block, membership_witness, ordered_pair,
    step, streamed, strip_paths, skew_weight,
)
from streaming_induction import partitions  # noqa: E402


@pytest.mark.parametrize("m", range(7))
def test_complete_ordered_two_insertions(m):
    for part in partitions(m):
        shape = tuple(part)
        np.testing.assert_allclose(ordered_pair(shape), pair_sequential(shape), atol=1e-13, rtol=0)


@pytest.mark.parametrize("k", (1, 2, 3, 4))
@pytest.mark.parametrize("sign", (1, -1))
def test_signed_sectors_against_independent_young_actions(k, sign):
    for m in range(9-k):
        for part in partitions(m):
            shape = tuple(part)
            actual = streamed(shape, k, sign)
            np.testing.assert_allclose(actual, direct(shape, k, sign), atol=1e-13, rtol=0)
            np.testing.assert_allclose(actual.T @ actual, np.eye(len(actual)), atol=1e-13)
            masses = {}
            for end, _, contents in strip_paths(shape, k, sign):
                masses[end] = masses.get(end, 0.) + skew_weight(contents, sign)**2
            np.testing.assert_allclose(list(masses.values()), 1., atol=1e-14)


@pytest.mark.parametrize("sign", (1, -1))
def test_local_inverses_and_star_across_changing_corner_counts(sign):
    for n in range(6):
        for part in partitions(n):
            base = tuple(part)
            for k in range(4):
                for end, _, _ in strip_paths(base, k, sign):
                    rows, cols, a = fused_block(base, end, sign)
                    assert cols[0] == STAR and len(cols) == len(rows)
                    np.testing.assert_allclose(a.T @ a, np.eye(len(a)), atol=1e-14)


@pytest.mark.parametrize("sign", (1, -1))
def test_causal_query_reads_every_bit(sign):
    for b in range(1, 6):
        for bits in product((0, 1), repeat=b):
            for i in range(b):
                old, emitted, query = membership_witness(bits, i, extra=7)
                x = add_content(old, query)
                outcomes = list(step(old, emitted, query, sign))
                mass = sum(abs(a)**2 for _, _, q, a in outcomes if add_content(emitted, q) == x)
                assert abs(mass - bits[i]) < 1e-14
