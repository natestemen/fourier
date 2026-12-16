"""Precision and exact rational checks for the arbitrary-precision exterior proof."""

from fractions import Fraction
from math import prod
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from exterior_resources import integer_masses, precision  # noqa: E402


@pytest.mark.parametrize("capacity,width", [(1, 1), (2, 3), (5, 4), (256, 8),
                                            (2**160+1, 512)])
@pytest.mark.parametrize("error", [Fraction(1, 2), Fraction(1, 1000),
                                    Fraction(3, 2**751)])
def test_uniform_guards(capacity, width, error):
    p = precision(capacity, width, error)
    assert p.arithmetic <= error / 2 < 2*p.arithmetic
    assert p.arithmetic + p.slots*p.synthesis_per_slot <= error
    assert p.log_error < Fraction(1, 4)
    assert p.pre_rounding_error < Fraction(1, 1 << (p.mass_bits + 2))
    assert p.rounds >= 4*(4*width+4)
    assert p.rounds & (p.rounds-1) == 0


@pytest.mark.parametrize("x,y,width", [
    ((), (), 1),
    ((1,), (0,), 1),
    ((0,), (), 1),
    ((1, 4, 7, 10, 14), (0, 3, 5, 9, 13), 4),
    ((0, 127, 255), (126, 128), 8),
    ((7, 9, 17, 31), (1, 8, 15, 25), 5),
    ((2, 5, 10, 15), (0, 4, 7, 11), 4),
])
def test_integer_moments_match_independent_products(x, y, width):
    # Exercise the reference beyond the 48-bit public angle cap of the prototype.
    plan = precision(len(x)+1, width, Fraction(1, 1 << 55))
    assert plan.angle_bits > 48
    row, col = integer_masses(x, y, width, plan)
    for own, other, words in [(x, y, row), (y, x, col)]:
        for a, word in zip(own, words, strict=True):
            direct = Fraction(prod(abs(a-b) for b in other),
                              prod(abs(a-b) for b in own if a != b))
            error = abs(Fraction(word, 1 << plan.mass_bits) - direct)
            assert word > 0
            assert error < Fraction(1, 1 << plan.mass_bits)
            assert error / direct <= Fraction(1, 1 << (plan.angle_bits+4))
