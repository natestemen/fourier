"""Physical code, true ordered products and noncommuting sample interpolation."""
import numpy as np
import pytest

from experiments import merge_collective as mc, merge_flow as mf
from experiments import merge_reservoir as mr, merge_sweep as ms


@pytest.mark.parametrize("k", [1, 2, 3])
def test_transfer_and_adjoint_on_every_injection(k):
    names, _, lift = mr.injection_code(k)
    q = np.array([sum(v >= k for v in x)/k for x in names])
    raw = mr.transfer(k, np.ones(k)/k)
    y = mc.projected(k)[0]
    erasure = np.maximum(-y, 0.)
    scale = k/np.sqrt(2-q[:, None])
    np.testing.assert_allclose(raw @ (scale*lift), lift @ erasure, atol=1e-13)
    np.testing.assert_allclose(scale*(raw.T @ lift), lift @ erasure.T, atol=1e-13)


@pytest.mark.parametrize("s", [0., .27, .63, 1.])
def test_true_weighted_generator_with_adjoint_and_no_leakage(s):
    k = 2
    gen = mr.direct_generator(k, s)
    _, _, lift = mr.injection_code(k)
    eps = 1.e-5
    def u(t):
        return mf.rank_polar(k, t/np.sqrt(k))
    expected = u(s).T @ ((u(s+eps)-u(s-eps))/(2*eps))
    np.testing.assert_allclose(gen @ lift, lift @ expected, atol=2e-9)


def test_shared_histogram_respects_matrix_order():
    k = 2
    def expr(z):
        a = mr.ordered_star(k, 1, "A", z).toarray()
        b = mr.ordered_star(k, 5, "B", z).toarray()
        c = mr.transfer(k, z).toarray()
        return a @ c @ b - b @ c.T @ a
    expected = expr(np.ones(k)/k)
    assert np.linalg.norm(expected) > .1
    nodes = [1, 2, 4, 8, 16]
    vals = [mr.empirical_average(k, r, expr) for r in nodes]
    assert np.linalg.norm(vals[0]-expected) > .1
    np.testing.assert_allclose(sum(w*x for w, x in zip(ms.weights(nodes), vals, strict=True)),
                               expected, atol=1e-12)


def test_one_row_band_travel_and_right_order():
    target, early, late, holes = mr.last_interval(14, .989, 2, 8)
    high = holes >= 9
    diff = target - early @ late
    np.testing.assert_allclose(late.T @ late, np.eye(15), atol=2.e-11)
    assert np.linalg.norm(diff[:, high], 2) < 3.3e-4
    assert np.linalg.norm(late[holes < 5][:, high], 2) < .002
    assert np.linalg.norm(diff[:, holes < 2], 2) > .17
    assert np.linalg.norm((target - late @ early)[:, high], 2) > .08
