"""Independent enumeration and combinatorial bounds, not gate timings."""

from math import comb, factorial
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from gi_capped_recursion import cutoff, depth_bound, path_resources


def _paths(n, threshold, indices=(), internal=()):
    if n <= threshold:
        yield indices, internal, n
        return
    b = n // 3
    for child in (n - b, 2 * b):
        yield from _paths(child, threshold, indices + (comb(n, b),), internal + (n,))


@pytest.mark.parametrize("m", [1, 6, 7, 8, 15, 16, 17, 26, 48, 91])
def test_exact_dynamic_program_against_every_path(m):
    from math import prod
    rec = path_resources(m)
    paths = list(_paths(m, cutoff(m)))
    assert rec["binary_leaves"] == len(paths)
    assert rec["binary_nodes"] == 2 * len(paths) - 1
    assert rec["depth"] == max(len(indices) for indices, _, _ in paths)
    assert rec["outer_squared"] == max(prod(indices) for indices, _, _ in paths)
    assert rec["including_leaf_squared"] == max(prod(idx) * factorial(j) for idx, _, j in paths)
    assert rec["max_internal_degree_sum"] == max(sum(seq) for _, seq, _ in paths)


@pytest.mark.parametrize("m", [64, 99, 511, 512, 513, 1023, 1024, 1025, 2048, 4096])
def test_height_mass_and_entropy_certificates(m):
    r = path_resources(m)
    # Test ceil(log2(m+1)) without relying on the production implementation.
    k = next(k for k in range(1, 32) if 2**k >= m + 1)
    assert r["cutoff"] == max(6, m // k**2)
    assert r["largest_leaf"] <= r["cutoff"]
    assert r["depth"] <= r["depth_bound"]
    assert r["binary_nodes"] < 2 ** (r["depth_bound"] + 1)
    s = r["max_internal_degree_sum"]
    assert s <= 3 * (m - 2) + 2 * r["depth"]
    # binom(n,b) <= (3/2)^n * 2^b <= (27/4)^(n/3),
    # from one term of Binomial(n,1/3). Cube to avoid any logarithms.
    assert r["outer_squared"]**3 * 4**s <= 27**s
    assert r["including_leaf_squared"] <= r["outer_squared"] * factorial(r["cutoff"])


def test_rounding_asymmetry_and_identical_children_counted_twice():
    assert sorted(leaf for _, _, leaf in _paths(8, 6)) == [4, 6]
    assert sorted(leaf for _, _, leaf in _paths(9, 6)) == [6, 6]


def test_guards():
    for bad in (True, 0, -10, 1.5):
        with pytest.raises(ValueError):
            depth_bound(bad)
    with pytest.raises(ValueError):
        path_resources(100, degree_guard=99)
