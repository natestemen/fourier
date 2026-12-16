"""Ribbon exchange against signed block swaps in skew Young modules."""

from math import comb
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from strip_exchange import direct_exchange, exchange, ribbons, square_cauchy  # noqa: E402
from fourier.diagrams import partitions  # noqa: E402


def check(base, end, h):
    actual = exchange(base, end, h)
    expected, residual = direct_exchange(base, end, h)
    np.testing.assert_allclose(expected, actual.matrix, atol=2e-14, rtol=0)
    assert np.linalg.norm(residual) < 2e-14
    np.testing.assert_allclose(actual.matrix.T @ actual.matrix, np.eye(len(expected)),
                               atol=2e-14, rtol=0)
    return actual


def test_every_small_ribbon_block_including_empty_and_forced_runs():
    blocks = total = 0
    for n in range(8):
        for end in partitions(n):
            end = tuple(end)
            for m in range(n+1):
                for base in partitions(m):
                    base = tuple(base)
                    try:
                        r = ribbons(base, end)
                    except ValueError:
                        continue
                    for v in range(len(r.low)+1):
                        actual = check(base, end, len(r.up_end)+v)
                        assert len(actual.matrix) == comb(len(r.low), v)
                        blocks += 1
                        total += len(actual.matrix)
    assert (blocks, total) == (932, 1081)


@pytest.mark.parametrize("base,end", [
    ((2, 1, 1), (4, 2, 2, 1, 1)),    # two vertical chains and a horizontal pair
    ((6, 4, 2), (7, 5, 3, 1)),       # four singleton components
    ((4, 2), (6, 4, 2)),             # three separated horizontal chains
    ((1,), (6, 2, 1)),               # a long connected ribbon with bends
    ((4, 3, 2, 1), (5, 4, 3, 2, 1)), # degree-two and -three compound matrices
    ((), (18,)), ((), (1,)*18),       # forced long row and column
])
def test_long_chains_and_multiple_components(base, end):
    r = ribbons(base, end)
    for h in range(len(r.up_end), len(r.up_end)+len(r.low)+1):
        check(base, end, h)


def test_endpoint_sign_corrections_are_essential():
    actual = check((2, 1, 1), (4, 2, 2, 1, 1), 3)
    assert actual.row_phases == (-1, 1, 1)
    assert actual.col_phases == (1, -1, 1)
    assert np.linalg.norm(actual.matrix-actual.one_particle) > 1.
    np.testing.assert_allclose(actual.one_particle.T @ actual.one_particle,
                               np.eye(3), atol=1e-14)


def test_invalid_boundaries_do_not_silently_create_channels():
    with pytest.raises(ValueError, match="two-by-two"):
        exchange((), (2, 2), 2)
    with pytest.raises(ValueError, match="base"):
        exchange((2,), (1, 1), 1)
    with pytest.raises(ValueError, match="length"):
        exchange((), (3,), 2)
    with pytest.raises(ValueError, match="need"):
        square_cauchy((4, 5), (1, 3))
