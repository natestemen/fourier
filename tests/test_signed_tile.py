"""Same-character rectangular recoupling, including stars and empty strips."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from signed_tile import (  # noqa: E402
    direct_tile, fast_tile, stream_tile, stream_with_residual, tile_bases,
)
from streaming_induction import partitions  # noqa: E402


def _cases(n, sign):
    shapes = [tuple(shape) for t in range(n+1) for shape in partitions(t)]
    for R in shapes:
        for S in shapes:
            h, k = n-sum(S), n-sum(R)
            inputs, outputs = tile_bases(R, S, h, sign)
            assert (inputs, outputs) == tile_bases(S, R, k, sign)
            if inputs:
                yield R, S, h, k


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("n", range(8))
def test_mirror_and_direct_block_exchange(n, sign):
    for R, S, h, k in _cases(n, sign):
        a, residual = stream_with_residual(R, S, h, sign)
        assert np.linalg.norm(residual) < 2e-14
        np.testing.assert_allclose(a.T @ a, np.eye(len(a)), atol=2e-14, rtol=0)
        for b in (stream_tile(S, R, k, sign), direct_tile(R, S, h, sign),
                  fast_tile(R, S, h, sign),
                  stream_tile(R, S, h, sign, all_shuffles=False)):
            np.testing.assert_allclose(a, b, atol=2e-14, rtol=0)


def test_vertical_stars_last_phase_is_observable():
    R, S = (2, 1, 1), (2, 1)
    inputs, _ = tile_bases(R, S, 2, -1)
    assert inputs[-1] == (S, 1)
    matrix = stream_tile(R, S, 2, -1)
    np.testing.assert_allclose(matrix[:, -1], [-np.sqrt(8/15), np.sqrt(1/6), np.sqrt(3/10)],
                               atol=1e-14)
    # Moving the canonical star to the front would flip this column.
    wrong = matrix.copy()
    wrong[:, -1] *= -1
    assert np.linalg.norm(wrong-fast_tile(R, S, 2, -1)) > 1.9


@pytest.mark.parametrize("sign", [-1, 1])
def test_empty_sides_and_illegal_sizes(sign):
    for R, S, h in [((2,), (1,), 1), ((1,), (2,), 0), ((2,), (2,), 0)]:
        np.testing.assert_array_equal(fast_tile(R, S, h, sign), [[1.]])
    assert fast_tile((2,), (1, 1), 0, sign).shape == (0, 0)
    with pytest.raises(ValueError, match="nonnegative"):
        fast_tile((2,), (), 1, sign)


def test_wrong_character_rejected():
    with pytest.raises(ValueError, match="sign"):
        tile_bases((), (), 0, 0)
