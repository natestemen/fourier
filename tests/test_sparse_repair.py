"""Finite matrix checks for coherent repair of a failed unitary corner."""
from itertools import product
from math import ceil, comb, pi, sin, sqrt

import numpy as np
import pytest


def close(a, b):
    np.testing.assert_allclose(a, b, atol=1e-11, rtol=0)


def tensor(*args):
    result = np.array([[1.0]])
    for m in args:
        result = np.kron(result, m)
    return result


def packet(q, seed, e=0):
    """Raw 4x4 trial with unrelated data actions on success and failure."""
    rng = np.random.default_rng(seed)

    def unitary():
        return np.linalg.qr(rng.normal(size=(2, 2))+1j*rng.normal(size=(2, 2)))[0]

    v, bad, free = unitary(), unitary(), unitary()
    good_coeff = np.diag([sqrt(1-q*q)+e, sqrt(1-q*q)-e])
    bad_coeff = np.sqrt(np.eye(2)-good_coeff**2)
    u = np.block([[v @ good_coeff, v @ bad_coeff @ free],
                  [bad @ bad_coeff, -bad @ good_coeff @ free]])
    close(u.conj().T @ u, np.eye(4))
    return u, v, bad


def amplify(u, amplitude, rounds, start_failed):
    """One extra attenuation flag, with explicit input/output reflections."""
    c = sin(pi/(4*rounds+2))/amplitude
    s = sqrt(1-c*c)
    trial = tensor([[c, s], [s, -c]], u)
    good = np.diag([1., 1., 0., 0., 0., 0., 0., 0.])
    initial = np.roll(np.roll(good, 2, axis=0), 2, axis=1) if start_failed else good
    walk = trial @ (2*initial-np.eye(8)) @ trial.conj().T @ (np.eye(8)-2*good)
    return np.linalg.matrix_power(walk, rounds) @ trial


@pytest.mark.parametrize("q", [0.5, 0.25, 0.125, 0.04, 0.01])
def test_failed_state_returns_with_correct_phase(q):
    u, v, bad = packet(q, 0)
    restore = amplify(u.conj().T, q, ceil(1/q), True)
    fixed = restore[:, 2:4] @ bad
    close(fixed, np.eye(8, 2))
    completed = amplify(u, sqrt(1-q*q), 1, False) @ fixed
    close(completed, np.eye(8, 2) @ v)


@pytest.mark.parametrize("limit", [1, 2, 3])
def test_all_clean_corner_after_repair_and_flag_erasure(limit):
    count = 3
    q, s = 0.3, sqrt(1-0.3**2)
    packets = [packet(q, seed) for seed in range(count)]
    targets = tensor(*(v for _, v, _ in packets))
    actual = np.zeros_like(targets)
    # Compute the complete projected output, summing all failure histories
    # in amplitude. Final inverse flag preparation contributes one s or q.
    for bits in product([0, 1], repeat=count):
        slots, failures = [], 0
        for bit, (u, v, _) in zip(bits, packets):
            if not bit:
                slots.append(s*u[:2, :2])
            elif failures < limit:
                recover = amplify(u.conj().T, q, ceil(1/q), True)
                finish = amplify(u, s, 1, False)
                slots.append(q*finish[:2, :4] @ recover[:4, 2:4] @ u[2:, :2])
                failures += 1
            else:
                # An untouched failed packet has no overlap with clean work.
                slots.append(np.zeros_like(v))
        actual += tensor(*slots)
    overflow = sum(comb(count, i)*q**(2*i)*s**(2*(count-i))
                   for i in range(limit+1, count+1))
    close(actual, (1-overflow)*targets)
    # Isometry error includes every work register, not just the clean corner.
    error_gram = 2*np.eye(len(targets))-targets.conj().T @ actual-actual.conj().T @ targets
    close(error_gram, 2*overflow*np.eye(len(targets)))


@pytest.mark.parametrize("q", [0.5, 0.1, 0.01])
def test_nearby_exact_unitary_acts_also_on_failed_inputs(q):
    e = q*q/200
    u, v, _ = packet(q, 42, e)
    f = u[:, :2]
    l, _, r = np.linalg.svd(f[2:, :])
    g = np.vstack([sqrt(1-q*q)*v, q*l @ r])
    x = (g @ f.conj().T
         + (np.eye(4)-g @ g.conj().T) @ (np.eye(4)-f @ f.conj().T))
    left, _, right = np.linalg.svd(x)
    adjusted = left @ right @ u
    close(adjusted[:, :2], g)
    close(adjusted.conj().T @ adjusted, np.eye(4))
    assert np.linalg.norm(adjusted-u, 2) < 18*e/q
