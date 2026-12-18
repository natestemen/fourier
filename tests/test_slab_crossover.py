"""Independent counts for the grouped-grid angle comparison."""

from fractions import Fraction
from math import isqrt, pi, sin, sqrt
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from direct_qft_precision_schedule import column_precision_schedule
from exterior_resources import precision
from slab_crossover import compare, digit_angles, direct_angles, grid_slots, ranked_caps, sweep


def test_direct_counts_against_level_schedule():
    generators = tree = digits = 0
    for level in range(1, 1026):
        digits += (level-1).bit_length()
        if level >= 2:
            plan = column_precision_schedule(level, Fraction(1, 10**6))
            calls = 2*(isqrt(level-1)+1)+1
            generators += calls*(level-1)
            tree += calls*(plan.corner_capacity-1)
        assert direct_angles(level) == (generators, tree)
        assert digit_angles(level) == digits


def _partitions(n, maximum):
    if not n:
        yield ()
    for top in range(min(n, maximum), 0, -1):
        for tail in _partitions(n-top, top):
            yield (top,)+tail


def test_ranked_cap_holds_for_saved_shape_and_padded_chunks():
    for w in range(1, 26):
        caps = ranked_caps(w)
        for size in range(w+1):
            for shape in _partitions(size, size):
                sizes = []
                for j in range(w.bit_length()):
                    r = 1 << j
                    band = shape[r-1:2*r-1]
                    # Row and column reading can differ exactly in this case.
                    if len(band) >= 2 and band[0] >= 2:
                        sizes.append(sum(band))
                sizes.sort(reverse=True)
                assert len(sizes) <= len(caps)
                assert all(a <= v for a, v in zip(sizes, caps))
    assert ranked_caps(63) == (42, 25, 18, 14)


def test_mixed_slots_by_literal_pairs_and_cut_order():
    for w in range(1, 80):
        bands = []
        for j in range(w.bit_length()):
            r = 1 << j
            h = [w//i for i in range(r, min(2*r, w+1))]
            v = [min(r, w//i-r+1) for i in range(1, w//r+1)]
            bands.append((h, v))
        for n in (w, 2*w, 20*w):
            modes = 1+(isqrt(1+8*n)-1)//2
            cells = slots = 0
            for j in reversed(range(len(bands))):
                for k in range(len(bands)):
                    early = j > k
                    # Increasing row position means decreasing j. Every
                    # predecessor of an early pair is also early.
                    if early:
                        assert all(a > b for a in range(j, len(bands))
                                   for b in range(k+1))
                    for h in bands[j][int(early)]:
                        for v in bands[k][int(not early)]:
                            cells += 1
                            slots += min(h, v, modes)
            assert grid_slots(n, w) == (cells, slots)


@pytest.mark.parametrize("n,m", [(9, 3), (100, 16), (1000, 16), (10**6, 8)])
def test_transfer_multiplicities_and_box_rounds(n, m):
    row = compare(n, m)
    # One Fourier call per extraction. Two axes, two extractions for
    # saving and two for restoring. Only the final half need Young actions.
    chunk = row.width
    assert row.chunk_fourier == 8*m*sum(direct_angles(chunk))
    assert row.chunk_actions == 4*m*chunk*(chunk-1)//2
    assert row.unsorts == n*(n-1)
    assert row.band_fourier == 4*m*sum(sum(direct_angles(a)) for a in row.band_caps)
    assert row.band_actions == 4*m*sum(a*(a-1)//2 for a in row.band_caps)
    assert row.digits == 4*m*(2*digit_angles(chunk)+sum(map(digit_angles, row.band_caps)))
    d = (2*n).bit_length()
    k = 1+(isqrt(1+8*n)-1)//2
    t = precision(k, d, Fraction(1, 10**6)).rounds
    assert row.box_per_particle == (2*t+1)*(2*d+1)
    f = (k-1).bit_length()
    rounds = (row.dense_per_particle//f-1)//2
    assert sqrt(1 << f)*sin(pi/(4*rounds+2)) <= 1
    assert 196*(rounds-1)**2 < 121*(1 << f) <= 196*rounds**2


def test_sweep_uses_total_including_children():
    row = sweep(10**6)
    assert row.chunks == 8
    assert row.cells == 356201920
    assert row.particles == 28657674816
    assert row.direct == 803180066561583
    assert row.box_per_particle == 44075
    assert 2.03 < row.box_total/row.direct < 2.04
    assert row.dense_total < row.direct < row.box_total
    assert sweep(100, 7).box_total == min(compare(100, m).box_total for m in range(2, 8))


def test_selected_angle_proxy_changes_order_on_large_samples():
    below, above = sweep(2_000_000), sweep(3_000_000)
    assert (below.chunks, above.chunks) == (10, 12)
    assert 1.26 < below.box_total/below.direct < 1.27
    assert .96 < above.box_total/above.direct < .97


@pytest.mark.parametrize("n,m", [(0, 3), (10, 0), (10, 1), (10, 11), (10, True)])
def test_invalid_public_layout(n, m):
    with pytest.raises(ValueError):
        compare(n, m)
