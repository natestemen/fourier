"""Padding, transported Young carriers, and stable mixed-only band routing."""
from itertools import permutations, product
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from band_routing import Band, capacities, panel_stages  # noqa: E402
from streaming_induction import partitions, tableaux, young_generator  # noqa: E402
from strip_lift import representation  # noqa: E402


@pytest.mark.parametrize("ell", [2, 6, 7, 12])
def test_exact_capacity_products_including_perfect_powers(ell):
    for w in (1, 2, 7, 8, 63, 64, 65, 3**ell-1, 3**ell, 3**ell+1, 10**12+39):
        caps = capacities(w, ell)
        assert caps[0].first == 0 and caps[-1].stop == w
        for j, (lo, hi, width) in enumerate(caps):
            assert lo == (caps[j-1].stop if j else 0)
            assert hi**ell <= w**(j+1) < (hi+1)**ell
            assert width**ell <= w**(ell-j) < (width+1)**ell
            assert w//(lo+1) <= width
            for k in range(j, ell):
                assert (hi*caps[k].width)**ell <= w**(ell+1)


def _reading(shape):
    return tuple(i for i, count in enumerate(shape, 1) for _ in range(count))


def test_all_small_translated_bands_are_straight_young_copies():
    # Include every shorter active size at the same public cap.
    nontrivial = 0
    for n in range(1, 9):
        for part in partitions(n):
            shape = tuple(part)
            full = tableaux(shape)
            for lo, hi, width in capacities(8, 6):
                band = shape[lo:hi]
                assert len(band) <= hi and all(x <= width for x in band)
                prefix, suffix = _reading(shape[:lo]), _reading(shape)[sum(shape[:hi]):]
                words = [prefix+tuple(r+lo for r in t)+suffix for t in tableaux(band)]
                indices = [full.index(word) for word in words]
                nontrivial += bool(lo and len(indices) > 1 and suffix)
                for i in range(1, sum(band)):
                    # Compare full columns so leakage out of the copy also fails.
                    actual = young_generator(shape, len(prefix)+i)[:, indices]
                    expected = np.zeros_like(actual)
                    expected[indices] = young_generator(band, i)
                    np.testing.assert_allclose(actual, expected, atol=2e-14, rtol=0)
    assert nontrivial


def test_reseed_after_motion_with_a_fixed_padding_box():
    # At capacity eight, rows 3 and 4 of (2,2,2,1) give the band (2,1).
    # Add a spectator in row one and move the whole band to positions 1–3.
    full, band = (3, 2, 2, 1), (2, 1)
    row, col = (1, 1, 2), (1, 2, 1)
    move = representation(full, (4, 5, 6, 7, 1, 2, 3, 8))

    def moved(word):
        physical = (1, 1, 2, 2)+tuple(r+2 for r in word)+(1,)
        return move[:, tableaux(full).index(physical)]

    # The extracted matrix unit |col><row| in the transported copy.
    i, j = tableaux(band).index(col), tableaux(band).index(row)
    result = sum(representation(band, g)[i, j]
                 * (representation(full, g+(4, 5, 6, 7, 8)) @ moved(row))
                 for g in permutations((1, 2, 3))) / 3
    np.testing.assert_allclose(result, moved(col), atol=2e-14, rtol=0)
    assert np.count_nonzero(abs(result) > 1e-12) > 1
    assert all(word[-1] == 1 for word, a in zip(tableaux(full), result) if abs(a) > 1e-12)


@pytest.mark.parametrize("ell", [2, 6, 11])
def test_public_stages_use_only_mixed_pairs_and_linear_reseeding(ell):
    for left, right in product((1, 2, 5), (1, 3, 6)):
        a, b = ([Band(side, c, j) for c in range(size) for j in range(ell)]
                for side, size in enumerate((left, right)))
        order = a+b
        # A mix of empty slots and nontrivial lengths on this fixed wiring.
        lengths = {x: (x.chunk+3*x.index+x.panel) % 4 for x in order}
        boxes = {x: [(x, i) for i in range(lengths[x])] for x in order}
        records = [r for x in order for r in boxes[x]]
        assignments = 0
        for stage in panel_stages(left, right, ell):
            h, v = set(stage.horizontal), set(stage.vertical)
            assignments += len(h)+len(v)
            assert not h & v
            for x, y in stage.swaps:
                assert (x in h and y in v) or (y in h and x in v)
                assert (x.index <= y.index) if x in h else (y.index <= x.index)
                i = order.index(x)
                assert order[i+1] == y
                start = sum(lengths[t] for t in order[:i])
                end = start+lengths[x]+lengths[y]
                records[start:end] = records[start+lengths[x]:end]+records[start:start+lengths[x]]
                order[i:i+2] = y, x
        assert assignments <= 3*ell**2*(left+right)
        assert order == b+a
        assert records == [r for x in b+a for r in boxes[x]]
