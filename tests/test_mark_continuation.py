"""Component checks for the two independent mark frame corrections."""
from math import inf

import numpy as np
import pytest

from experiments import mark_continuation as mc, mark_transport as mt

CASES = [(2, 2, (5, 4, 2)), (3, 2, (5, 4, 3, 2, 1)),
         (2, 1, (4, 2, 1, 1)), (1, 1, (7, 1))]


@pytest.mark.parametrize("p,r,t", CASES)
def test_integer_padding_and_singular_endpoint(p, r, t):
    gamma, lam = mt.endpoints(p, r, t)
    data = mt.model(p, r, t)
    infinite = mc.fiber(p, r, data.paths, inf)
    expected = np.diag([int(w in data.top) for w in data.paths])
    np.testing.assert_allclose(infinite.legal, expected, atol=1e-12)
    for shift in (0, 1, 3):
        fiber = mc.fiber(p, r, data.paths, shift)
        h = p+shift
        padded = tuple(r+x for x in gamma)+(r,)*(2*h-len(gamma)-len(lam))
        padded += tuple(r-x for x in reversed(lam) if x < r)
        other = mt.model(h, r, padded)
        idx = [other.paths.index(tuple(x if x>r-p else x-2*shift for x in w))
               for w in data.paths]
        assert len(idx) == len(other.paths)
        new_frame = other.frame[idx]
        np.testing.assert_allclose(fiber.legal, new_frame @ new_frame.T, atol=2e-12)
        np.testing.assert_allclose(fiber.shifted[-1]*(h+r),
                                   other.last[np.ix_(idx, idx)], atol=2e-12)


@pytest.mark.parametrize("p,r,t", CASES)
def test_fractional_height_and_copy_symmetry(p, r, t):
    data = mt.model(p, r, t)
    for shift in (.01, .625, 1.1, 27.25):
        fiber = mc.fiber(p, r, data.paths, shift)
        e = fiber.legal
        assert abs(np.trace(e)-len(data.top)) < 1e-10
        np.testing.assert_allclose(e @ e, e, atol=1e-12)
        for s in fiber.swaps:
            np.testing.assert_allclose(s @ e, e @ s, atol=1e-12)
        for i, h in enumerate(fiber.shifted):
            assert np.linalg.eigvalsh(e @ h @ e - e/(i+1)).min() > -1e-11
            for b in fiber.shifted[:i]:
                np.testing.assert_allclose(b @ h, h @ b, atol=1e-12)


@pytest.mark.parametrize("p,r,t", CASES[:3])
def test_group_average_repairs_naive_polar(p, r, t):
    data = mt.model(p, r, t)
    naive, _ = mc.transport(p, r, t, 4, average=False)
    frame, floor = mc.transport(p, r, t, 4)
    assert floor > .95
    np.testing.assert_allclose(frame @ frame.T, data.frame @ data.frame.T, atol=2e-12)
    errors = []
    for i, swap in enumerate(data.swaps):
        top = mt._swap(data.top, i)
        errors.append(np.linalg.norm(swap @ naive-naive @ top, 2))
        np.testing.assert_allclose(swap @ frame, frame @ top, atol=2e-12)
    assert max(errors) > 1e-3


@pytest.mark.parametrize("base,end,g", [
    ((1,), (2, 1), .23), ((2, 1), (3, 2, 1), .15),
    ((2, 1), (4, 2, 1), .3), ((3, 2), (4, 3, 2), .15),
    ((), (3, 1), .21), ((2, 1), (3, 3, 1), .13),
])
def test_skew_fork_matches_hecke_on_every_generator(base, end, g):
    assert max(mc.skew_defects(base, end, g)) < 5e-10
