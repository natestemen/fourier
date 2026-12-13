from fractions import Fraction
from itertools import permutations
from math import factorial, sqrt
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from gi_edge_score_encoder import (LiteralEncoder, LiteralSpectator, predicted_pullback,
                                   product_trace_pullback, score_masses)


@pytest.mark.parametrize("m,t", [(2, 1), (3, 1), (2, 2)])
def test_literal_w_isometry_and_vectorized_score_for_all_edges(m, t):
    lab = LiteralEncoder(m, t)
    np.testing.assert_allclose(lab.w.T @ lab.w, lab.projector, atol=4e-14, rtol=0)
    scale = sqrt(factorial(m) * (m - 1) * lab.D / (2**t - 1))
    np.testing.assert_allclose(lab.w, lab.vectorized_scores() * scale, atol=4e-15, rtol=0)
    # In particular all row- and column-only logical amplitudes are annihilated.
    for i in range(m):
        np.testing.assert_allclose(lab.w[:, i*m:(i+1)*m].sum(axis=1), 0, atol=2e-15)
        np.testing.assert_allclose(lab.w[:, i::m].sum(axis=1), 0, atol=2e-15)


@pytest.mark.parametrize("m,t", [(2, 1), (3, 1), (2, 2)])
def test_literal_pullback_and_postselection_for_all_secrets(m, t):
    lab = LiteralEncoder(m, t)
    herald, hit = map(float, score_masses(m, t))
    for s in lab.ps:
        actual = lab.pullback(s)
        # Absolute tolerance relative to the physical state, not to 1.
        np.testing.assert_allclose(actual, predicted_pullback(s, t), atol=1e-13 * herald)
        assert np.trace(actual) == pytest.approx(herald, rel=1e-13, abs=0)
        assert sum(actual.diagonal()[i*m+s[i]] for i in range(m)) == pytest.approx(
            hit, rel=1e-13, abs=0)


@pytest.mark.parametrize("m", [2, 3, 4, 7])
def test_exact_two_physical_copy_success(m):
    d, r = 2 * factorial(m)**2, m - 1
    herald, hit = score_masses(m, 1)
    assert herald == Fraction(m * r, d**2)
    assert hit / herald == Fraction(2 * r, m**2)
    assert hit - herald / m == Fraction(r * (m - 2), m * d**2)


@pytest.mark.parametrize("s", list(permutations(range(3))))
@pytest.mark.parametrize("t", [1, 2, 3, 5])
def test_factorized_physical_trace_on_nonabelian_secrets(s, t):
    m = len(s)
    actual = product_trace_pullback(s, t)
    herald, hit = map(float, score_masses(m, t))
    np.testing.assert_allclose(actual, predicted_pullback(s, t), atol=1e-13 * herald)
    assert np.trace(actual) == pytest.approx(herald, rel=1e-13, abs=0)
    assert sum(actual.diagonal()[i*m+s[i]] for i in range(m)) == pytest.approx(
        hit, rel=1e-13, abs=0)


def test_known_gain_and_guards():
    herald, hit = score_masses(3, 1)
    assert herald == Fraction(1, 864) and hit - herald / 3 == Fraction(1, 7776)
    for t in range(1, 8):
        herald, hit = score_masses(2, t)
        assert 2 * hit == herald
    with pytest.raises(ValueError):
        LiteralEncoder(3, 2)
    with pytest.raises(ValueError):
        score_masses(3, 0)
    with pytest.raises(ValueError):
        predicted_pullback((0, 0), 1)


@pytest.mark.parametrize("m", [2, 3])
def test_literal_spectator_isometry_and_null_readout(m):
    lab = LiteralSpectator(m)
    gram = sparse.kron(sparse.eye(lab.d), lab.projector, format="csr")
    assert sparse.linalg.norm(lab.w.T @ lab.w - gram) < 1e-12
    null = lab.pullback()
    assert sparse.linalg.norm(null * lab.d**2 - gram) < 1e-12
    assert null.diagonal().sum() == pytest.approx((m-1)**2/lab.d)
    np.testing.assert_allclose(lab.readout_law(null), 1/m**2, atol=1e-15, rtol=0)


@pytest.mark.parametrize("m,bias", [(2, Fraction(0)), (3, Fraction(5, 2592))])
def test_literal_spectator_pullback_and_sign_readout_for_all_secrets(m, bias):
    lab = LiteralSpectator(m)
    gram = sparse.kron(sparse.eye(lab.d), lab.projector, format="csr")
    for s, shift in zip(lab.ps, lab.shifts, strict=True):
        actual = lab.pullback(s)
        twisted = [s.index(j)*m+s[i] for i in range(m) for j in range(m)]
        expected = gram + sparse.kron(shift, lab.projector[twisted, :], format="csr")
        assert sparse.linalg.norm(actual * lab.d**2 - expected) < 1e-12
        assert actual.diagonal().sum() == pytest.approx((m-1)**2 / lab.d)
        # If x is discarded, the heralded logical pair really is uniform.
        edges = actual.diagonal().reshape(lab.d, m, m).sum(axis=0)
        np.testing.assert_allclose(edges / edges.sum(), 1/m**2, atol=1e-14, rtol=0)
        # No use of the secret in this measurement: it enters only when scoring.
        output = lab.readout_law(actual)
        assert output.sum() == pytest.approx(1.0)
        assert output.min() >= 0
        assert sum(output[i, j] for i, j in enumerate(s)) - 1/m == pytest.approx(
            float(bias), abs=1e-15)
