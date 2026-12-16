"""The full signed maps, including nonempty boundary paths on both sides."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from open_window import (  # noqa: E402
    complement, staircase_input, staircase_path, swap_input, verify,
)
from fused_frontier import _initial  # noqa: E402


@pytest.mark.parametrize("r,s,v,h,width,height", [
    ((), (), (1, 1, 1), (1, 1, 1), 0, 0),
    ((1,), (1,), (1, 1), (1, 1), 3, 2),
    ((2, 1), (2, 1), (2, 1), (1, 2), 2, 2),
    ((2, 1), (2, 1), (2, 1, 0), (1, 2), 2, 3),
    ((2, 1), (2, 1), (2, 1, 1), (1, 2, 1), 2, 2),
    ((1,), (2,), (2, 1), (1, 1, 2), 2, 1),
    ((3, 2, 1), (3, 2, 1), (2, 1), (2, 1), 3, 3),
])
@pytest.mark.parametrize("order", range(3))
def test_complete_open_identity(r, s, v, h, width, height, order):
    start, u, aligned, predicted = verify(r, s, v, h, width, height, order)
    np.testing.assert_allclose(u.T @ u, np.eye(len(u)), atol=5e-14)
    np.testing.assert_allclose(aligned, predicted, atol=5e-14)
    if len(u) == 135:
        assert {mask.bit_count() for _, mask in start} == {1, 2, 3, 4}
        assert len({path[len(v)] for path, _ in start}) > 1
        assert np.max(abs(aligned-u)) > .5


def test_surjective_for_full_complementary_input_space():
    r = s = (2, 1)
    v, h, width, height = (2, 1), (1, 2), 2, 2
    p, q = len(v), len(h)
    other = set(_initial(tuple(height+q-x for x in v), tuple(width+p-y for y in h),
                         complement(r, width+p, height), complement(s, width, height+q), True))
    assert other == {swap_input(label, p, q, width, height)
                     for label in _initial(v, h, r, s, True)}


@pytest.mark.parametrize("k", [4, 8, 13, 20])
def test_entire_interval_of_diagonal_cut_lengths(k):
    r = k//4
    for length in range(k*r+1):
        old, cells = staircase_path(k, length)
        assert sum(old)+length == k*(k+1)//2
        for t in range(length):
            block = cells[t:t+r]
            assert len({i for i, _ in block}) == len({j for _, j in block}) == len(block)


@pytest.mark.parametrize("k,r", [(8, 2), (16, 4), (35, 8)])
def test_variable_nonuniform_degree_vectors(k, r):
    rng = np.random.default_rng(8100+k)
    for _ in range(20):
        table = np.zeros((k, k), dtype=int)
        for _ in range(r):
            for i, j in enumerate(rng.permutation(k)):
                table[i, j] |= rng.integers(2)
        left, top = staircase_input(table, r)
        assert left[-1] == top[-1] == tuple(range(k, 0, -1))
        assert left[0] == top[0]
        assert sum(left[0]) == k*(k+1)//2-k*r+int(table.sum())


@pytest.mark.parametrize("k", [2, 4])
def test_flat_inverse_row_for_half_filled_grids(k):
    from itertools import combinations, product
    from math import comb
    from double_pieri import grid_column

    size = k//2
    left, right = ((size, -1),)*k, ((size, 1),)*k
    v = tuple(tuple(x for x in ((i+1)//2,)*size+(i//2,)*size if x)
              for i in range(1, k+1))
    h = tuple((size,)*j for j in range(1, k+1))
    choices = [tuple(int(j in pick) for j in range(k)) for pick in combinations(range(k), size)]
    count = 0
    support = comb(k, size)**size
    for table in product(choices, repeat=k):
        if any(sum(col) != size for col in zip(*table)):
            continue
        covered = all(table[i][j]+table[i+1][j] == 1
                      for i in range(0, k, 2) for j in range(k))
        amp = grid_column(table, left, right).get((v, h), 0.)
        assert abs(amp**2-int(covered)/support) < 1e-13
        count += int(covered)
    assert count == support


@pytest.mark.parametrize("v,h", [((0, 0), (0, 0)), ((2, 2), (2, 2)),
                                 ((0, 1, 0), (0, 1))])
def test_empty_full_and_padded_margins(v, h):
    _, u, aligned, predicted = verify((), (), v, h)
    assert u.shape == (1, 1)
    np.testing.assert_allclose(aligned, predicted, atol=5e-14)
