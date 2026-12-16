"""Crossed recouplings routed on two trees give the full Fourier isometry."""
from itertools import permutations
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from recoupling_tree import check, check_column, tree, tree_column  # noqa: E402


@pytest.mark.parametrize("n", range(1, 6))
def test_every_small_permutation(n):
    assert check(n) < 2e-13


@pytest.mark.parametrize("n", [6, 7])
@pytest.mark.parametrize("row_comb,col_comb", [(False, False), (False, True), (True, False), (True, True)])
def test_larger_shapes_and_orders(n, row_comb, col_comb):
    rows, cols = tree(n, comb=row_comb), tree(n, comb=col_comb)
    g = tuple(range(1,n,2)) + tuple(range(0,n,2))
    assert check_column(g, rows, cols) < 3e-13
    expected = tree_column(g, rows, cols)
    for schedule in ("cols", "rows"):
        actual = tree_column(g, rows, cols, schedule=schedule)
        assert max(abs(actual.get(key,0)-expected.get(key,0))
                   for key in actual.keys() | expected.keys()) < 3e-13


def test_counts_erase_and_distinct_inputs_interfere():
    n = 4
    rows = cols = tree(n)
    columns = [tree_column(g, rows, cols) for g in permutations(range(n))]
    assert len(set().union(*columns)) == len(columns)
    for i, u in enumerate(columns):
        for j, v in enumerate(columns):
            assert sum(u[k]*v.get(k, 0.) for k in u) == pytest.approx(float(i == j), abs=2e-13)
