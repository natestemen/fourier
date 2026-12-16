"""Open rectangles with two nonempty processed edges and pending matches."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from double_pieri import cell  # noqa: E402
from frontier_cell import expand_endpoints, expanded_column  # noqa: E402
from pieri_stream import strip_paths  # noqa: E402
from streaming_induction import partitions  # noqa: E402


def distance(a, b):
    return sum((a.get(key, 0)-b.get(key, 0))**2 for key in a.keys() | b.keys())**0.5


@pytest.mark.parametrize("sign", [-1, 1])
def test_open_rectangle_at_all_small_valleys(sign):
    count = 0
    for m in range(5):
        for shape in partitions(m):
            base = tuple(shape)
            for a in range(4):
                for c in range(4):
                    if m+a+c > 7:
                        continue
                    for r in {end for end, *_ in strip_paths(base, a, sign)}:
                        for s in {end for end, *_ in strip_paths(base, c, -sign)}:
                            for match in (0, 1):
                                actual = expanded_column(base, r, s, match, sign)
                                expected = expand_endpoints(
                                    r, s, sign, cell(base, r, s, match, sign, -sign))
                                assert distance(actual, expected) < 2e-14
                                assert abs(sum(x*x for x in actual.values())-1) < 2e-14
                                count += 1
    assert count > 1000


def test_both_shuffle_phases_matter():
    args = ((2, 1), (3, 1), (2, 2, 1), 1, 1)
    right = expanded_column(*args)
    wrong = expanded_column(*args, omit_right_sign=True)
    assert distance(right, wrong) > 1
