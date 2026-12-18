"""Both sides of the staircase, including nontrivial complete-row carriers."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from seed_both import reference  # noqa: E402
from staircase_grid import grouped_axis, staircase_transform  # noqa: E402


def test_stable_band_grouping_moves_only_complete_rows():
    shapes = ((2, 2, 1), (1, 1))
    image, gl = grouped_axis(shapes, False)
    domain, gr = grouped_axis(shapes, True)
    assert image == ((1, 0, (2, 1)), (1, 3, (1,)), (0, 4, (2,)), (0, 6, (1,)))
    assert domain == ((0, 0, (2,)), (0, 2, (1,)), (1, 3, (2, 1)), (1, 6, (1,)))
    assert gl == (4, 5, 0, 1, 2, 6, 3)
    assert gr == (0, 1, 3, 4, 5, 2, 6)


@pytest.mark.parametrize("left,right", [((2, 2), (2, 2)), ((5,), (2, 3)), ((3, 2), (5,))])
def test_staircase_all_columns(left, right):
    actual, leak = staircase_transform(left, right)
    assert leak < 3e-14
    np.testing.assert_allclose(actual, reference(sum(left)), atol=3e-14, rtol=0)
    np.testing.assert_allclose(actual.T @ actual, np.eye(len(actual)), atol=3e-14, rtol=0)


def test_omitting_the_live_switch_loses_an_irrep_component():
    # The shape (2,2,1) has a nontrivial (2,1) band on rows 2 and 3.
    wrong, leak = staircase_transform((5,), (2, 3), omit_switch=True)
    assert leak > 0.1
    assert np.linalg.norm(wrong-reference(5)) > 1


def test_undo_is_a_young_action_on_both_output_words():
    wrong, _ = staircase_transform((2, 2), (2, 2), omit_undo=True)
    assert np.linalg.norm(wrong-reference(4)) > 1
