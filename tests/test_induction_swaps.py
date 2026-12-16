"""Full physical-space tests for the balanced content swap product."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from induction_swaps import (  # noqa: E402
    Ray, apply_cut, block, cuts, decode, induction_swaps, initial_columns,
    successor, swaps_at_cut, terminal,
)
from streaming_induction import direct_induction_matrix, partitions  # noqa: E402


@pytest.mark.parametrize("size", range(8))
def test_all_induction_columns_and_complete_internal_residual(size):
    for partition in partitions(size):
        shape = tuple(partition)
        actual, residual = induction_swaps(shape)
        expected = direct_induction_matrix(shape)
        np.testing.assert_allclose(actual, expected, atol=5e-14, rtol=0)
        # A Frobenius bound also controls the residual of every superposition.
        assert np.linalg.norm(residual) < 5e-14
        np.testing.assert_allclose(actual.T @ actual, np.eye(len(actual)), atol=5e-14)


@pytest.mark.parametrize("shape", [(2,), (2, 1), (2, 2), (3, 2, 1)])
def test_product_covers_every_wire_and_each_cut_is_a_physical_involution(shape):
    rays, inputs = initial_columns(shape)
    np.testing.assert_allclose(inputs.T @ inputs, np.eye(inputs.shape[1]), atol=5e-14)
    internal = {i for i, ray in enumerate(rays) if successor(ray) is not None}
    rng = np.random.default_rng(341)
    arbitrary = rng.normal(size=len(rays)) + 1j * rng.normal(size=len(rays))
    arbitrary /= np.linalg.norm(arbitrary)
    sources, targets = [], []
    for cut in cuts(0, sum(shape) + 1):
        swaps = swaps_at_cut(rays, *cut)
        sources.extend(s.source for s in swaps)
        targets.extend(successor(rays[s.source]) for s in swaps)
        # Include arbitrary nonzero amplitudes on the receiving subspaces.
        moved = apply_cut(arbitrary, swaps)
        assert abs(np.linalg.norm(moved) - 1) < 1e-13
        np.testing.assert_allclose(apply_cut(moved, swaps), arbitrary, atol=5e-14)
        np.testing.assert_allclose(apply_cut(arbitrary, swaps[::-1]), moved, atol=5e-14)
    assert set(sources) == internal and len(sources) == len(internal)
    required = {
        (t, w, y)
        for t, w, _ in rays
        for y in block(w[:t])[1] if y is not None
    }
    assert set(targets) == required and len(targets) == len(required)


def test_zero_content_is_distinct_from_activation_and_occurrences_repeat():
    w = (0, 1, -1, 0)
    assert decode(w) == ((2, 2), (1, 1, 2, 2))
    assert block(w)[1] == (None, 0)
    assert successor(Ray(0, w, 0)) == (1, w, 0)
    assert successor(Ray(3, w, 0)) == (4, w, 0)
    assert successor(Ray(1, w, -1)) == (3, (0, -1, 1, 0), -1)
    with pytest.raises(ValueError, match="internal"):
        terminal(Ray(3, w, 0))


def test_wrong_cut_order_leaves_garbage_even_though_the_full_map_is_isometric():
    shape = (2,)
    actual, residual = induction_swaps(shape, reverse_order=True)
    physical = np.vstack((actual, residual))
    np.testing.assert_allclose(physical.T @ physical, np.eye(len(actual)), atol=5e-14)
    assert np.linalg.norm(actual - direct_induction_matrix(shape)) > 0.5
    assert np.linalg.norm(residual) > 0.9
