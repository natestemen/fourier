"""Check every seed column and residual from the compressed skew action."""
from itertools import product
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from skew_action import action_check, chunk_check  # noqa: E402
from streaming_induction import partitions  # noqa: E402
from strip_lift import extensions  # noqa: E402


@pytest.mark.parametrize("n", range(3, 8))
def test_skew_generators_including_leakage(n):
    count = 0
    for part in partitions(n-3):
        base = tuple(part)
        for end in {s for s, _ in extensions(base, 3)}:
            for cutoff in (1, 2, 4):
                err, gram = action_check(base, end, cutoff)
                assert max(err, gram) < 2e-14
                count += 1
    assert count == [9, 15, 36, 69, 126][n-3]


def test_equal_color_transposition_needs_its_sign():
    args = ((2, 1), (3, 2, 1), 3)
    assert action_check(*args, omit_sign=True)[0] > 2
    assert action_check(*args)[0] < 2e-14


@pytest.mark.parametrize("base", [(2,), (1, 1)])
def test_coarse_color_sectors_against_singleton_grid(base):
    count = 0
    for a, b, c, d, e in product((-1, 1), repeat=5):
        runs = ((3, a), (2, b), (1, c))
        for right in (((2, d), (2, e)), ((1, d), (3, e))):
            size, err = chunk_check(base, runs, right)
            assert err < 1e-13
            count += size
    assert count > 50
