"""Physical replacement with a core below a bounded number of rows."""

import numpy as np
import pytest

from experiments import merge_tableau as mt, pieri_stream as ps


@pytest.mark.parametrize("old,outer", [
    ((), ()), ((3, 2, 1), (4, 3, 2, 1)), ((4, 2), (6, 3, 1)),
    ((5, 4, 3, 2), (6, 4, 3, 2)), ((6, 4, 2), (7, 5, 3, 1))])
def test_two_low_rotations(old, outer):
    rows, cols, a = ps.fused_block(old, outer, 1)
    for cap in range(-4, 9):
        hi_out = [i for i, row in enumerate(rows) if ps.add_content(outer, row) > cap]
        hi_in = [i for i, row in enumerate(cols) if not row or old[row-1]-row > cap]
        full, v, center, w = mt.factor(a, hi_out, hi_in)
        eye = np.eye(len(full))
        for op in (full, v, center, w):
            np.testing.assert_allclose(op.T @ op, eye, atol=3e-12)
        np.testing.assert_allclose(v[:len(hi_in)], eye[:len(hi_in)], atol=3e-12)
        np.testing.assert_allclose(w[:len(hi_out)], eye[:len(hi_out)], atol=3e-12)
        np.testing.assert_allclose(w @ center @ v.T, full, atol=3e-12)


@pytest.mark.parametrize("shape,stars", [((2,), 3), ((2, 1), 2), ((3, 1), 2), ((2, 2), 2)])
@pytest.mark.parametrize("cap", [-1, 0, 1])
def test_transfer_powers_by_content(shape, stars, cap):
    links, rows, cols = mt.transfer(shape, stars, cap)
    m = len(cols)
    np.testing.assert_allclose(links[m:, :-m].T @ links[m:, :-m],
                               np.eye(len(links)-m), atol=1e-12)
    direct = ps.direct(shape, stars, 1)
    power = np.eye(len(links), m)
    for degree in range(2*(sum(shape)+stars)+1):
        power = links @ power
        expected = direct * (rows[:, None]+cols[None, :] == degree)
        np.testing.assert_allclose(power[-m:], expected, atol=1e-12)


@pytest.mark.parametrize("shape", [(5, 2), (4, 2, 1), (4, 3, 1)])
def test_interval_resolvent_with_earlier_letters(shape):
    from experiments import square_recoupling as sr

    n, d = sum(shape), len(shape)
    paths = sr.words((), shape)
    last = np.array([shape[word[-1]-1] - word[-1] for word in paths])
    identity = np.eye(len(paths))
    internal = np.zeros_like(identity)
    for start in range(n-1, -1, -1):
        if start < n-1:
            swap = list(range(n))
            swap[start], swap[-1] = swap[-1], swap[start]
            internal += sr.action((), shape, tuple(swap))
        resolvent = np.linalg.inv(internal + (d+1)*identity)
        assert np.trace(resolvent)/len(paths) <= d/(n-start) + 1e-12
        # Use more stringent caps than 2D to test nontrivial projections.
        for cap in range(1-d, 2*d+1):
            event = np.diag((last <= cap).astype(float))
            diff = (cap+2*d+1)*resolvent - event
            assert np.linalg.eigvalsh(diff).min() >= -2e-12
