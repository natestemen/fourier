"""Collective rotation, boundary norms and order of the residual."""
from math import sqrt

import numpy as np
import pytest
from scipy.linalg import expm

from experiments import merge_collective as mc, merge_flow as mf


@pytest.mark.parametrize("k", [2, 3, 4])
def test_exact_collision_count_and_compressed_generators(k):
    words, valid, bad = mc.chart(k)
    others = sorted(set(range(len(words)))-set(valid)-set(bad))
    ranks = np.array([len(y) for y in mc.rooks(k)])
    for j, (lift, restricted) in enumerate(zip(mc.parallel(k), mc.projected(k), strict=True)):
        np.testing.assert_allclose(lift[np.ix_(valid, valid)], restricted, atol=1e-14)
        np.testing.assert_allclose(lift[np.ix_(others, valid)], 0, atol=1e-14)
        cross = lift[np.ix_(bad, valid)]
        for r in range(k+1):
            h = k-r
            out = cross[:, ranks == r]
            squares = 2*r*h/k if j < 2 else 2*(h+1)*r*(r-1)/k**2
            assert np.linalg.norm(out, 2)**2 == pytest.approx(squares, abs=2e-13)


@pytest.mark.parametrize("k", [2, 3])
def test_repair_cancels_excursions(k):
    words, valid, bad = mc.chart(k)
    for lift, restricted in zip(mc.parallel(k), mc.projected(k), strict=True):
        coupling = np.zeros_like(lift)
        coupling[np.ix_(bad, valid)] = lift[np.ix_(bad, valid)]
        repaired = lift-coupling+coupling.conj().T
        actual = expm(.67*repaired)[:, valid]
        ideal = np.eye(len(words))[:, valid] @ expm(.67*restricted)
        np.testing.assert_allclose(actual, ideal, atol=2e-14)
        assert np.linalg.norm(expm(.67*lift)[:, valid]-ideal, 2) > .1


@pytest.mark.parametrize("k", [2, 3, 4])
def test_quadratic_generator_correction(k):
    y, z, x = mc.projected(k)
    s = .003
    def coeff(s):
        return (mf.flow(k, s/sqrt(k))/sqrt(k)-y)/s**2
    actual = 8*coeff(s)/3-2*coeff(2*s)+coeff(4*s)/3
    np.testing.assert_allclose(actual, mc.comm(x, z), rtol=0, atol=2e-6)


@pytest.mark.parametrize("k", [2, 3, 4])
def test_first_and_corrected_orders(k):
    for corrected in [False, True]:
        err = []
        for s in [.1, .05]:
            u = mf.rank_polar(k, s/sqrt(k))
            v = mc.pulses(k, s, corrected=corrected)
            err.append(np.linalg.norm(v-u, 2))
        assert err[0]/err[1] == pytest.approx(16 if corrected else 8, rel=.02)


def test_five_pulses_alone_still_fail_at_balance():
    k = 3
    err = np.linalg.norm(mf.rank_polar(k, 1/sqrt(k))-mc.pulses(k, 1.), 2)
    assert .26 < err < .28
