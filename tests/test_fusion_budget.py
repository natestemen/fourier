"""The recursion arithmetic is conditional on efficient coherent rectangles."""

from fractions import Fraction as F
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from fusion_budget import child_bounds, powers, sufficient_split  # noqa: E402


def test_area_and_interval_powers():
    assert powers() == (F(4, 5), F(5, 12), F(2, 5), F(26, 25), F(36, 25))
    assert powers(conversion=F(1, 3)) == powers()
    assert powers(excess=F(1, 4)).full >= F(3, 2)
    for saving, bands in [(0, 15), (F(1, 4), 3), (F(1, 32), 15)]:
        with pytest.raises(ValueError):
            powers(saving=saving, bands=bands)


@pytest.mark.parametrize("saving,bands", [(F(1, 4), 15), (F(1, 8), 16), (F(1, 16), 64)])
def test_piecewise_linear_bound_in_log_n_of_b(saving, bands):
    a, crossover, alpha, q, p = powers(saving, bands, F(1, 100))
    assert p < F(3, 2)
    assert 2 * crossover == F(1, 2) + a * crossover
    # All candidate powers are affine on each side of the crossover.
    for x in (0, crossover, F(1, 2), 1):
        budget = alpha + q * x
        assert min(2*x, F(1, 2) + a*x) <= budget
        assert max(x + F(1, 4), x * (1 + F(1, bands))) <= budget
    # Neither of the original estimates fits at b=sqrt(n).
    assert alpha + q / 2 < 1


def test_recursive_slack_for_rounded_splits():
    k, ratios = sufficient_split()
    assert ratios["panel"] <= F(1, 2) < child_bounds(k-1)["panel"]
    assert ratios["whole"] + ratios["small"] <= F(1, 4)
    assert max(ratios["gather"], ratios["action"]) < 1
