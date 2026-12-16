"""Exact residue tests, explicit paired symmetrizers and folded schedules."""

from fractions import Fraction
from itertools import product
from math import sqrt
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from mark_cleanup import (  # noqa: E402
    canonical, dimension, down_law, paired_columns, paths, precursor_paths, unfold,
)
from streaming_induction import partitions  # noqa: E402


def test_down_interlacing_and_strengthened_gap_bound_exactly():
    for n in range(1, 23):
        for shape in partitions(n):
            law = down_law(tuple(shape))
            assert sum(q for q, _ in law.values()) == 1
            for u, (q, residue) in law.items():
                assert residue == q > 0
                tail = sum(w/(v-u)**2 for v, (w, _) in law.items() if v != u)
                assert tail <= q-Fraction(1, n)


@pytest.mark.parametrize("n", range(1, 8))
def test_symmetrizer_on_all_common_predecessors(n):
    shapes = [tuple(z) for z in partitions(n)]
    common_wrong_total = 0
    for left, right in product(shapes, repeat=2):
        for old, u, phi, projected, jm_phi in paired_columns(left, right):
            np.testing.assert_allclose(jm_phi, u*phi, atol=1e-14, rtol=0)
            if left == right:
                q = dimension(old)/dimension(left)
                expected = sqrt(q/dimension(left))*np.eye(dimension(left))
                assert abs(np.vdot(projected, projected)-q) < 2e-14
            else:
                common_wrong_total += 1
                expected = np.zeros_like(phi)
            np.testing.assert_allclose(projected, expected, atol=1e-14, rtol=0)
    if n >= 2:
        assert common_wrong_total > 0


@pytest.mark.parametrize("p,r,kmax", [(1, 3, 4), (2, 2, 6), (3, 2, 5), (3, 3, 4)])
def test_reconstruct_canonical_schedule_from_every_exposed_path(p, r, kmax):
    rect = [tuple(t) for n in range(p*r+1) for t in partitions(n)
            if len(t) <= p and max(t, default=0) <= r]
    count, mixed, repeated = 0, False, False
    for lam in rect:
        for k in range(1, kmax+1):
            for parts in partitions(sum(lam)+k):
                gamma = tuple(parts)
                if len(gamma) > p or len(gamma) < len(lam) or any(
                        x > y for x, y in zip(lam, gamma)):
                    continue
                legal = {tuple(x+p for x in w) for w in paths(lam, gamma)}
                assert legal and min(min(w) for w in legal) >= 1
                expected = min(legal)
                seen = set()
                for nu, signed in precursor_paths(p, r, lam, gamma, rect):
                    seen.add(nu)
                    assert sorted(map(abs, signed)) == sorted(expected)
                    w = unfold(signed)
                    assert w in legal
                    assert canonical(w) == expected
                    mixed |= min(signed) < 0 < max(signed)
                    repeated |= len(set(w)) < len(w)
                    count += 1
                assert seen
    assert count > 0 and mixed
    if p >= 2:
        assert repeated


def test_histogram_does_not_specify_order_even_at_the_same_mark_type():
    # Both skew Schur functions equal s_(2,1). The second is a rotated copy.
    def top_words(start, stop):
        return {tuple(x+2 for x in w) for w in paths(start, stop)}

    first = top_words((), (2, 1))
    second = top_words((1,), (2, 2))
    assert first == {(2, 1, 3), (2, 3, 1)}
    assert second == {(1, 3, 2), (3, 1, 2)}
    assert {tuple(sorted(w)) for w in first | second} == {(1, 2, 3)}
    assert {canonical(w) for w in first | second} == {(2, 1, 3), (1, 3, 2)}
    with pytest.raises(ValueError, match="seam"):
        unfold((1, 0, -2))
