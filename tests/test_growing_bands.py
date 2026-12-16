"""Check the growing band schedule independently of all local synthesis bounds."""
from fractions import Fraction
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
from band_routing import capacities  # noqa: E402
from growing_bands import parameters, ratios, schedule  # noqa: E402


@pytest.mark.parametrize("ell", [*range(6, 37), 64, 127, 256, 511, 1024])
def test_margins(ell):
    _, c, r, m = parameters(ell)
    assert 2*(4+2*ell*(3*ell+1)) <= c
    assert 4*(4+2*ell*(ell+1)) <= c
    assert 4096*c*ell**2 <= r < 8192*c*ell**2
    assert m == r**ell
    assert 2*(1-Fraction(1, 2*ell))**ell >= 1
    panel, gather, action, grid = ratios(ell)
    assert panel <= Fraction(1, 8)
    assert gather < action == 1-Fraction(1, 8*ell)
    assert grid < Fraction(1, 2)


def test_integer_schedule_and_cutoffs():
    for t in [1, 2, 64, 128, 512, 4000, 10_000, 100_000, 1_000_000]:
        for n in [2**(t-1), 2**(t-1)+1]:
            e, _, _, m = schedule(n)
            top = (2*n-1).bit_length()
            u = (2*top-1).bit_length()
            assert e**2*u >= top
            assert e == 6 or (e-1)**2*u < top
            assert (m & (m-1)) == 0
    for e in [7, 21, 61]:
        for w in [2, 3, 2**e-1, 2**e, 2**e+1, 2**145+533]:
            bands = capacities(w, e)
            assert bands[0].first == 0 and bands[-1].stop == w
            for i, band in enumerate(bands):
                assert band.stop**e <= w**(i+1) < (band.stop+1)**e
                assert (band.stop*band.width)**e <= w**(e+1)
