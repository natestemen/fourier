from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from folded_crossing import fold  # noqa: E402
from prefix_amortization_probe import corner_contents  # noqa: E402
from streaming_induction import add_row, reference_a  # noqa: E402
from window_moments import (  # noqa: E402
    advance, build_summary, compare_summary, nested_overlap, selected_columns, vertex_summary,
)


def _path(shape, rows):
    shapes, contents = [shape], []
    for r in rows:
        shape = add_row(shape, r)
        contents.append(shape[r - 1] - r)
        shapes.append(shape)
    return shapes, tuple(contents)


def test_repeated_content_across_multiple_time_cuts():
    # Repeated box contents are distinct events. The initially far leaves
    # include several addable corners and have genuinely varying weights.
    shapes, c = _path(tuple(range(64, 0, -1)), (1, 1, 2, 2, 2, 3))
    assert c[0] == c[4]
    summary = build_summary(shapes[0], c, 45)
    assert any(leaf.count >= 4 and not leaf.band.near for leaf in summary.leaves)
    for start, end, degree in [(0, 2, 31), (2, 4, 17), (4, 6, 3)]:
        summary = advance(summary, c[start:end], c[end:], degree)
        assert compare_summary(summary, shapes[end]) < 1e-13
    assert len(summary.leaves) == 1
    assert abs(summary.leaves[0].moments[0] - 1) < 1e-13


def test_far_taylor_error_decreases_with_order():
    shapes, c = _path(tuple(range(48, 0, -1)), (1, 2))
    errors = []
    for order in (0, 4, 12):
        parent = build_summary(shapes[0], c, order + 3)
        child = advance(parent, c[:1], c[1:], 3)
        errors.append(compare_summary(child, shapes[1]))
    assert errors[0] > 1e-10
    assert errors[2] < errors[1] < errors[0]
    assert errors[2] < 1e-13


def test_left_child_forgets_unused_marks_without_advancing():
    shape = tuple(range(35, 0, -1))
    marks = (35, 15, 1, -13, -35)
    parent = build_summary(shape, marks, 8)
    left = advance(parent, (), marks[:2], 8)
    assert len(left.leaves) < len(parent.leaves)
    assert compare_summary(left, shape) < 1e-60


def test_regular_logs_track_creation_removal_and_repeated_zero():
    shapes, c = _path((), (1, 1, 2, 2))
    assert c == (0, 1, -1, 0)
    summary = build_summary((), c, 5)
    orders = []
    for i in range(4):
        orders.append(next(l.regular.order for l in summary.leaves if l.band.lo == 0))
        summary = advance(summary, c[i:i+1], c[i+1:], 4 - i)
        assert compare_summary(summary, shapes[i+1]) < 1e-60
    assert orders == [-1, 1, 0, -1]


def test_invalid_transition_arguments():
    parent = build_summary((), (0,), 7)
    with pytest.raises(ValueError, match="parent"):
        advance(parent, (0,), (0,), 5)
    with pytest.raises(ValueError, match="budget"):
        advance(parent, (), (), 8)


def test_vertex_overlap_from_two_independently_updated_base_summaries():
    shapes, c = _path(tuple(range(128, 0, -1)), (1, 2, 64, 65))
    base = build_summary(shapes[0], c, 42)
    child = advance(base, c[:2], c[2:], 23)
    # The vertex after the third edit has two descriptions. The base
    # prefix and the partition of the content line differ between them.
    fine = vertex_summary(base, c[:3], 4)
    coarse = vertex_summary(child, c[2:3], 4)
    assert compare_summary(fine, shapes[3]) < 1e-22
    assert compare_summary(coarse, shapes[3]) < 1e-17
    overlap = np.array(nested_overlap(fine, coarse, 2).tolist(), dtype=float)
    x, _ = corner_contents(shapes[3])
    alpha = reference_a(shapes[3])[2][:, 0]
    f, g = (fold(x, alpha, s.marks, 2, -s.radius, 2*s.radius).basis for s in (fine, coarse))
    assert g.shape[1] < f.shape[1] < len(x)
    np.testing.assert_allclose(f @ overlap, g, atol=1e-12, rtol=0)
    np.testing.assert_allclose(overlap.T @ overlap, np.eye(g.shape[1]), atol=1e-12, rtol=0)
    poles = c[:3]
    _, y = corner_contents(shapes[3])
    selected = reference_a(shapes[3])[2][:, [1 + y.index(t) for t in poles]]
    approx = np.array(selected_columns(fine, poles, 2).tolist(), dtype=float)
    # Every nonsingleton has |(x - center)/(center - y)| <= 1/8.
    np.testing.assert_allclose(f @ approx, selected, rtol=8**-3, atol=1e-13)
