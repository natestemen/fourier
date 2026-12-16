"""Independent record traces for the skew Young permutation network."""
from itertools import permutations
from pathlib import Path
from random import Random
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from young_routing import (  # noqa: E402
    apply_schedule, gather_schedule, route_schedule, split_controls,
)


def _wiring(schedule):
    return tuple((op.start, op.left, op.right, op.enabled is None) for op in schedule)


@pytest.mark.parametrize("n", range(9))
def test_every_permutation_and_public_wiring(n):
    ids = tuple(range(n))
    wiring = _wiring(route_schedule(ids))
    for g in permutations(ids):
        schedule = route_schedule(g)
        assert _wiring(schedule) == wiring
        # Record i must finish in slot g[i]. No dummy record is supplied.
        result = apply_schedule(ids, schedule)
        assert tuple(result[j] for j in g) == ids
        assert apply_schedule(result, schedule, inverse=True) == ids


def test_fixed_even_first_gather_and_adjoint():
    for n in range(130):
        schedule = gather_schedule(n, start=3)
        ids = tuple(range(n+5))
        interval = ids[3:3+n]
        for op in schedule:
            assert op.enabled is None
            assert 3 <= op.start < op.start+op.left+op.right <= 3+n
        result = apply_schedule(ids, schedule)
        assert result == ids[:3] + interval[::2] + interval[1::2] + ids[3+n:]
        assert apply_schedule(result, schedule, inverse=True) == ids


def _check_controls(g):
    """Recover each edge's color from both switch layers independently."""
    b = len(g)
    before, after, upper, lower = split_controls(g)
    assert len(before) == len(after) == b//2
    assert sorted(upper) == list(range((b+1)//2))
    assert sorted(lower) == list(range(b//2))
    for i, j in enumerate(g):
        down = (i % 2) ^ (before[i//2] if i//2 < b//2 else False)
        assert down == (j % 2) ^ (after[j//2] if j//2 < b//2 else False)
        assert (lower if down else upper)[i//2] == j//2


def test_large_random_and_long_alternating_cycles():
    rng = Random(1447)
    for n in [9, 15, 16, 17, 63, 64, 65, 255, 256, 257, 1023]:
        ids = tuple(range(n))
        records = ("prefix",) + ids + ("suffix",)
        # A cyclic shift connects all the pairs in one alternating component.
        for g in (ids[1:]+ids[:1], tuple(rng.sample(ids, n))):
            _check_controls(g)
            schedule = route_schedule(g, start=1)
            assert all(1 <= op.start < op.start+op.left+op.right <= n+1
                       for op in schedule)
            result = apply_schedule(records, schedule)
            assert result[0] == "prefix" and result[-1] == "suffix"
            assert tuple(result[1+j] for j in g) == ids
            assert apply_schedule(result, schedule, inverse=True) == records


@pytest.mark.parametrize("g", [(1,), (1, 1), (0, -1), (1, 2, 3)])
def test_reject_nonpermutations(g):
    with pytest.raises(ValueError, match="permutation"):
        route_schedule(g)
