"""Integer schedule checks and exact margins for the proposed 5/3 induction."""

from collections import Counter
from fractions import Fraction
from itertools import product
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import audit_recurrence as audit  # noqa: E402
from band_routing import Band, panel_stages  # noqa: E402


def test_rounded_chunks_and_splits():
    for m in (4, 5, 7, 16, 31):
        for b in range(2*m, 7*m+1):
            w = b // m
            assert 2*b < 3*m*w
            assert 2*((b+w-1)//w) <= 4*m
            for a in range(1, b):
                assert (a+w-1)//w + (b-a+w-1)//w <= 2*m
    for b in range(4, 4097):
        for a in (2*(b//4), b//2):
            assert b <= 4*min(a, b-a) <= 2*b


@pytest.mark.parametrize("left,right", product((1, 2, 5), (1, 3, 6)))
def test_panel_recursive_calls_against_public_schedule(left, right):
    # Count actual scheduled assignments, including identities, irrespective
    # of how often a band crosses another band within a stage.
    ell = audit.ELL
    visits = Counter()
    for stage in panel_stages(left, right, ell):
        visits.update(stage.horizontal)
        visits.update(stage.vertical)
    chunks = left + right
    assert len(visits) == chunks*ell
    assert max(visits.values()) <= 3*ell
    calls = 4*chunks + 2*(visits.total() + len(visits))  # include reset
    assert 2*calls <= audit.PANEL_C*chunks


@pytest.mark.parametrize("chunks", (1, 2, 3, 6))
def test_grid_charges_once_per_class_pair(chunks):
    # Trace the grouped column order of docs/qft/routing/band-grid.md §4. The small dense
    # QFT reference uses one band per chunk and does not test this grouping.
    ell = audit.ELL
    visits = Counter()
    rectangles = set()
    for j, i in product(range(ell), repeat=2):
        rows = [Band(0, c, i) for c in range(chunks)]
        cols = [Band(1, c, j) for c in range(chunks)]
        visits.update(rows)
        visits.update(cols)
        rectangles.update(product(cols, rows))
    assert len(rectangles) == (ell*chunks)**2
    assert len(visits) == 2*chunks*ell
    assert set(visits.values()) == {ell}
    calls = 4*(2*chunks) + 2*(visits.total() + len(visits))
    assert 4*calls == audit.GRID_C*(2*chunks)


def test_six_band_slack_including_both_whole_actions():
    assert (audit.PANEL_C, audit.GRID_C, audit.C) == (464, 352, 464)
    assert 2**23 < 4*audit.C/audit.BETA_LO**2 <= 2**24
    assert audit.ROOT**3 >= 8*audit.C*audit.SQRT2_HI
    assert audit.M == 2**144
    ratios = audit.child_ratios()
    assert ratios.panel < Fraction(15, 100)
    assert ratios.gather < Fraction(96, 100)
    assert ratios.action < Fraction(973, 1000)
    assert audit.WHOLE_ACTIONS == 2
    assert Fraction(2, 8*audit.C) <= ratios.full_whole == Fraction(1, 8)
    assert ratios.full_small < Fraction(1, 10**8)
    assert ratios.full_small + ratios.full_whole < Fraction(1, 4)


def test_recursive_multipliers_can_destroy_the_induction():
    # These examples use exact multiples n=M*w, so there is no floor slack.
    assert audit.full_child_ratio(1) == Fraction(1, 2**96)
    assert audit.full_child_ratio(audit.M) == 2**48  # one call per chunk pair
    log2_n = 2**96 + 1
    assert audit.full_child_ratio(log2_n) > 1
