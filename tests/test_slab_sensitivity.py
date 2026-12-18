"""Cross-check the additional signed path, wedge and witness charges."""
from fractions import Fraction
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from slab_sensitivity import boundary_slots, budget, original_sweep, sweep


def test_boundary_by_individual_run_and_digit():
    for w in range(1, 100):
        caps = [w//i for i in range(1, w+1)]
        for j in range(w.bit_length()):
            r = 1 << j
            caps += [min(r, w//i-r+1) for i in range(1, w//r+1)]
        for k in (2, 7, 18):
            signed = 2*sum(h*((1 << (min(h, k)-1).bit_length())-1) for h in caps)
            digits = sum(sum((i-1).bit_length() for i in range(1, h+1)) for h in caps)
            assert boundary_slots(w, k) == (signed, digits)


def test_price_break_even_is_exact_for_fixed_layout():
    a = budget(250_000, 13)
    assert .90 < a.rotations/a.grid.direct < .91
    assert .011 < a.headroom < .012
    assert a.rotations + a.headroom*a.contributions == a.grid.direct
    assert a.wedge == 2*a.grid.particles*a.cfg.capacity.bit_length()
    assert a.contributions == a.grid.cells*2*707*75*15
    assert a.signed > 0 and a.placement > 0


def test_reoptimize_after_pricing_classical_work():
    old = original_sweep(250_000)
    assert old.grid.chunks == 4
    assert 5.21 < old.original_rotations/old.grid.direct < 5.22
    for price in (Fraction(0), Fraction(1, 10)):
        a = sweep(250_000, price=price)
        cost = a.rotations+price*a.contributions
        assert (cost < a.grid.direct) == (price == 0)
        for m in (2, 5, 13, 25, 64):
            v = budget(250_000, m)
            assert cost <= v.rotations+price*v.contributions
    with pytest.raises(ValueError):
        sweep(250_000, price=-1)
