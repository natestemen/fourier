"""Exercise compressed Maya events, rank routing and the wedge schedule."""
from itertools import product
from math import factorial, isqrt
from pathlib import Path
from random import Random
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from local_circuits import _ties, star_cell
from open_cell_cost import (
    events, open_cell_cost, open_grid_cost, restore, stable_pack, subset, toggles,
)
from pieri_stream import difference, strip_paths
from shared_lookup_cost import cell_histogram
from streaming_induction import partitions


def test_pack_switches_and_zero_padding():
    def check(live):
        output = stable_pack(live)
        assert sorted(output) == list(range(len(live)))
        assert output[:sum(live)] == [i for i, flag in enumerate(live) if flag]

    for n in (1, 2, 4, 8):
        for live in product((0, 1), repeat=n):
            check(live)
    rng = Random(125)
    for n in (16, 64, 512, 4096):
        for _ in range(16):
            check([rng.randrange(2) for _ in range(n)])


def test_toggle_word_capacity_and_bottom_sentinel():
    for n in range(1, 17):
        k = 1+(isqrt(1+8*n)-1)//2
        assert toggles((), n) == (n-1,)
        for area in range(n+1):
            for part in partitions(area):
                shape = tuple(part)
                word = toggles(shape, n)
                assert len(word) < 2*k
                assert all(0 <= t < 2*n for t in word)
                occ = {t for t in range(2*n) if sum(h >= t for h in word) & 1}
                padded = shape+(0,)*(n-len(shape))
                assert occ == {v+n-1-i for i, v in enumerate(padded)}
                x = {x+1 for x in occ} | {0}
                assert len(word)+int(0 not in occ) <= 2*k
                assert {e.site for e in events(word, word) if e.dx} == {
                    t for t in range(2*n+1) if (t in x) != (t+1 in x)}


def test_geometry_cofactor_and_both_shape_directions():
    # The independent reference uses row-index ties and dense exterior
    # minors. Include both placements of a pending hit and tight n padding.
    seen = neg = 0
    for area in range(5):
        for part in partitions(area):
            mid = tuple(part)
            for a, b in product(range(4), repeat=2):
                if area+a+b > 7:
                    continue
                for r in {z for z, *_ in strip_paths(mid, a, -1)}:
                    for s in {z for z, *_ in strip_paths(mid, b, 1)}:
                        x, y, forced, _ = _ties(r, s)
                        for hit in (0, 1):
                            n = max(1, area+a+b+hit)
                            geom = events(toggles(r, n), toggles(s, n))
                            assert tuple(e.site-n for e in reversed(geom) if e.free(1)) == x
                            assert tuple(e.site-n for e in reversed(geom) if e.free(0)) == y[:-1]

                            def check(shape, peak, bit):
                                labels = x if peak else y
                                moves = difference(s, shape) if peak else difference(shape, r)
                                occupied = set(moves)-forced
                                if bit:
                                    occupied.add(None)
                                ranks = tuple(i for i, t in enumerate(labels) if t in occupied)
                                sign = (-1)**sum(t < f for t in occupied if t is not None
                                                for f in forced)
                                encoded = toggles(shape, n)
                                assert subset(geom, encoded, peak=peak, hit=bit) == (ranks, sign)
                                assert restore(geom, ranks, peak=peak) == (encoded, bit)
                                return sign

                            neg += check(mid, False, hit) < 0
                            for peak, bit, _ in star_cell(r, s, mid, hit, -1):
                                neg += check(peak, True, bit) < 0
                                seen += 1
    assert seen == 2031 and neg > 100


def test_wedge_signed_permutation_and_clean_inverse_digits():
    for p in range(1, 8):
        for v in range(p+1):
            seen = set()
            for digits in product(*(range(i+1) if i < v else (i,) for i in range(p))):
                sequence = [2*i for i in range(v)]+[0]*(p-v)
                for i in range(p-1, 0, -1):
                    for j in range(i):
                        if digits[i] <= j:
                            sequence[j], sequence[j+1] = sequence[j+1], sequence[j]
                assert sequence[v:] == [0]*(p-v)
                ranks = tuple(sum(t < x for t in sequence[:i]) if i < v else i
                              for i, x in enumerate(sequence))
                assert digits == ranks
                inversions = sum(x > y for i, y in enumerate(sequence[:v]) for x in sequence[:i])
                assert inversions == sum(i-d for i, d in enumerate(digits))
                seen.add(tuple(sequence))
            assert len(seen) == factorial(v)


def test_cost_components_and_grid():
    one = open_cell_cost(1414, 21, 1, 87)
    full = open_cell_cost(1414, 21, 1414, 87)
    assert one.total == 867161662 and one.wedges == 0
    assert full.total == 4424640676
    assert full.shapes == one.shapes and full.geometry == one.geometry
    for args in [(1, 1, 0, 3), (0, 1, 0, 2), (3, 5, 4, 6), (3, 2, 2, -1)]:
        with pytest.raises(ValueError):
            open_cell_cost(*args)
    for n, chunks in [(2, 2), (50, 5), (4096, 2)]:
        k, d = 1+(isqrt(1+8*n)-1)//2, (2*n).bit_length()
        assert open_grid_cost(n, chunks, 48).total == sum(
            count*open_cell_cost(k, d, p, 48).total
            for p, count in cell_histogram(n, chunks).items())
