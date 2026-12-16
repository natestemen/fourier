"""Register-level tests for the two-color walk and its address records."""
from itertools import combinations
from math import comb, log, sin, acos
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
from threshold_walk import (edge_rate, failure, mean_failure, minus_law,  # noqa: E402
                            revival_time, walk, witness)


@pytest.mark.parametrize("k", [4, 8, 12, 16])
def test_revival_from_actual_hadamard_test(k):
    d = revival_time(k)
    total = 0.
    for j in range(k//2+1):
        w, u = walk(k, range(2*j))
        signal = (-1)**(d//2+k//4)*(u @ np.linalg.matrix_power(w, d) @ u)
        wrong = (1-(-1)**j*signal)/2
        assert wrong == pytest.approx(failure(k, j), abs=2e-14)
        total += wrong*comb(k, j)*comb(k-j, j)*2**(k-2*j)
    assert mean_failure(k) == pytest.approx(total/comb(2*k, k), abs=2e-14)


def test_record_probabilities_both_time_directions():
    k = 8
    for j in range(1, k//2):
        for negative in combinations(range(k), 2*j):
            w, u = walk(k, negative)
            different = np.array([(i in negative) != ((i+1) % k in negative)
                                  for i in range(k)])
            for d in (1, 2, 5):
                r = np.linalg.matrix_power(w, d)
                expected = different*edge_rate(k, j, d)
                for state in (r @ u, r.T @ u):
                    np.testing.assert_allclose(minus_law(state), expected, atol=2e-14)


@pytest.mark.parametrize("k", [32, 64, 128, 1024, 4096])
def test_segment_witness(k):
    for d in range(1, k//8+1):
        j = witness(k, d)
        alpha = 1-4*j/k
        assert abs(alpha) <= .5
        assert abs(sin(d*acos(alpha))) > .4
        close = k//4-int(d%2 == 0)
        assert abs(sin(d*acos(1-4*close/k))) >= 2*d/k
        prob = edge_rate(k, j, d)
        trials = np.ceil(log(10*k)/prob)
        assert k*(1-prob)**trials <= .1
    assert k*mean_failure(k) < 1


def test_trajectory_with_arbitrary_unitary_completion():
    """The active block need only act correctly on one vector."""
    rng = np.random.default_rng(852)
    for k in (32, 64, 128):
        theta = acos(4/k)
        for start in range(k//8):
            end = min(k//8, start+3)
            a, b = start*theta, end*theta

            def frame(t):
                c, s = np.cos(t), np.sin(t)
                w = np.eye(5)
                w[:2, :2] = [[c, -s], [s, c]]
                return w

            other = np.eye(5, dtype=complex)
            other[1:, 1:] = np.linalg.qr(
                rng.normal(size=(4, 4)) + 1j*rng.normal(size=(4, 4))
            )[0]
            v = frame(b) @ other @ frame(a).T
            B, D = np.sin(a), np.sin(b)
            I = np.eye(5)
            f = np.linalg.solve(D*I-B*v, D*v-B*I)
            np.testing.assert_allclose(f.conj().T @ f, I, atol=2e-12)
            np.testing.assert_allclose(f[:, 0], frame(a+b)[:, 0], atol=2e-12)
