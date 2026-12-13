"""Direct matrix tests; the polynomial reduction is conditional on its detector."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from gi_phase_readout import instance, joint_effect, readout  # noqa: E402


@pytest.mark.parametrize("secret", [0, 1])
@pytest.mark.parametrize("complement", [False, True])
def test_noisy_two_copy_detector_extracts_secret(secret, complement):
    e = joint_effect(2, 2)
    if complement:
        e = np.eye(len(e)) - e
    r = readout(2, 2, secret, e, checks=4)
    assert r["gap"]*(1 if not complement else -1) > .05
    assert sum(r["deltas"]) == pytest.approx(r["gap"])
    assert np.all(r["success_by_i"] + 1e-12 >= 4*r["deltas"]**2)
    assert r["success_by_i"].mean() + 1e-12 >= 4*(r["gap"]/2)**2
    assert r["distributions"].sum(axis=1) == pytest.approx([1, 1])
    assert 0 < r["invalid_mass"] < 1
    assert r["verified_by_guess"][secret] == pytest.approx(1)
    assert r["verified_by_guess"][1-secret] == pytest.approx(1/16)
    assert r["verified_accept"] >= r["success_by_i"].mean() - 1e-12
    assert r["reflection_error"] < 1e-10
    assert r["clean_block_error"] < 1e-10


def test_null_is_not_declared_positive_by_spurious_candidates():
    r = readout(2, 2, 1, joint_effect(2, 2), null=True, checks=5)
    assert r["gap"] == pytest.approx(0)
    assert r["verified_by_guess"] == pytest.approx([1/32, 1/32])
    assert r["verified_accept"] == pytest.approx((1-r["invalid_mass"])/32)
    assert 0 <= r["verified_accept"] <= 1/32


def test_tight_known_candidate_on_non_self_inverse_permutation():
    # s=(1,2,0) has order 3; the wreath element h_s still has order 2.
    _, _, tau, hidden = instance(3, 1)
    e = len(tau)*hidden[3]/2
    r = readout(3, 1, 3, e)
    assert r["deltas"] == pytest.approx([.5])
    assert r["success_by_i"] == pytest.approx([1])
    assert r["verified_accept"] == pytest.approx(1)


def test_joint_interaction_with_identically_zero_first_hybrid():
    # Bias only when BOTH registers have the candidate, not on either marginal.
    _, _, tau, hidden = instance(2, 2)
    right = len(tau)*hidden[0] - np.eye(len(tau))
    e = .5*np.eye(len(tau)**2) + .25*np.kron(right, right)
    r = readout(2, 2, 0, e)
    assert r["deltas"] == pytest.approx([0, .25])
    assert r["success_by_i"][1] + 1e-12 >= .25


def test_uninformative_effect_can_reject_every_candidate():
    e = np.eye(8)/2
    r = readout(2, 1, 0, e)
    assert r["gap"] == pytest.approx(0)
    assert r["invalid_mass"] == pytest.approx(1)
    assert r["verified_accept"] == pytest.approx(0)


def test_generic_complex_imperfect_effect():
    _, _, tau, hidden = instance(3, 1)
    rng = np.random.default_rng(71)
    z = rng.normal(size=(len(tau), 3)) + 1j*rng.normal(size=(len(tau), 3))
    v, _ = np.linalg.qr(z)
    e = .15*np.eye(len(tau)) + .5*len(tau)*hidden[4]/2 + .2*(v @ v.conj().T)
    r = readout(3, 1, 4, e)
    assert .15 < r["gap"] < .4
    assert r["success_by_i"][0] + 1e-12 >= 4*r["gap"]**2
    assert r["reflection_error"] < 1e-10


@pytest.mark.parametrize("bad", [np.eye(7), np.eye(8)*2, np.triu(np.ones((8, 8)))])
def test_rejects_invalid_effect(bad):
    with pytest.raises(ValueError):
        readout(2, 1, 0, bad)


def test_dense_guard():
    with pytest.raises(ValueError):
        instance(3, 2)
