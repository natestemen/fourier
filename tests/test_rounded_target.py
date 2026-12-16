from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from rounded_target import bulk, check, outside
from pieri_stream import strip, transpose


@pytest.mark.parametrize("r,s,v,h,m", [
    ((1,), (1,), (1,), (1,), 2),
    ((2, 1), (2, 1), (1,), (1,), 2),
    ((1,), (2,), (1,), (1, 1), 2),
    ((1,), (1,), (1, 1), (1, 1), 2),
    ((2, 1), (2, 1), (2, 1), (1, 2), 2),
    ((1,), (1,), (1,), (1,), 4),
])
def test_full_enlarged_input_and_clean_recovery(r, s, v, h, m):
    got, wanted, frontier = check(r, s, v, h, m)
    assert len(frontier) > got.shape[1]
    assert any(mask for _, mask in frontier)
    np.testing.assert_allclose(got, wanted, atol=4e-14, rtol=0)
    np.testing.assert_allclose(got.T @ got, np.eye(got.shape[1]), atol=6e-14)


@pytest.mark.parametrize("side", [5, 11, 32, 90])
def test_bulk_geometry_and_rounding(side):
    shapes = [(side*side,), (1,)*(side*side), (side,)*side,
              (2*side,)+(1,)*(2*side), tuple(range(side, 0, -1))]
    for shape in shapes:
        prefix, columns, right, below = bulk(shape, side)
        assert len(columns) <= side and len(prefix) <= side
        assert max(prefix) <= side
        assert (len(right)+len(below))*side <= sum(shape)
        assert sum(columns+right+below) == sum(shape)
        for sign in (-1, 1):
            path = outside(prefix, 4, sign == -1)
            last = path[-1] if sign == -1 else transpose(path[-1])
            assert all(v % 4 == 0 for v in last)
            assert len(path) <= 4 and len(set(last)) <= (side+3)//4
            assert all(strip(a, b, sign) for a, b in zip(path, path[1:]))
