"""Dense checks for weak coherent exchange witnesses on physical permutations."""
from itertools import permutations
from math import sqrt

import numpy as np

from experiments.frame_resource import (amplify, bank_purity, bank_trial, calibrated,
                                        cycle_states, fourier_blocks, group_tables,
                                        left_exchange, regular_average, test_vector as witness_vector)
from experiments.one_sided import decode
from experiments.seed_both import reference
from experiments.strip_lift import representation


def test_challenge_and_target_from_class_functions():
    for n in (2, 3, 4):
        mul, inv = group_tables(n)
        for shape, b in fourier_blocks(n).items():
            d = len(b)
            chi = [np.trace(representation(shape, tuple(x + 1 for x in g)))
                   for g in permutations(range(n))]
            first, second = cycle_states(mul, inv, np.asarray(chi))
            basis = b.reshape(d*d, -1)
            compressed = basis.T @ basis
            np.testing.assert_allclose(first, np.kron(compressed, compressed)/d**2, atol=1e-13)
            np.testing.assert_allclose(second, left_exchange(b)/d**2, atol=1e-13)
            np.testing.assert_allclose([np.linalg.norm(first), np.linalg.norm(second)],
                                       np.ones(2), atol=1e-13)
            np.testing.assert_allclose(np.vdot(first, second), 1/d, atol=1e-13)


def test_arbitrary_complex_errors_unequal_shapes_and_spectators():
    n = 3
    mul, inv = group_tables(n)
    size = len(inv)**2
    blocks = fourier_blocks(n)
    rng = np.random.default_rng(337)
    random = rng.normal(size=(2*size, size)) + 1j*rng.normal(size=(2*size, size))
    noise = np.linalg.qr(random)[0].reshape(2, size, size)
    # A large nonsymmetric error, a separate reliable branch, and shape phases.
    clean = sum(np.exp(1j*i) * left_exchange(b) for i, b in enumerate(blocks.values()))
    complement = np.eye(size) - clean.conj().T @ clean
    trial = np.concatenate([noise * sqrt(.84), [.4 * (clean + complement)]])
    flat = trial.reshape(-1, size)
    np.testing.assert_allclose(flat.conj().T @ flat, np.eye(size), atol=1e-13)
    actual = regular_average(trial, mul, inv)
    expected = np.zeros_like(actual)
    amplitudes = {}
    for shape, b in blocks.items():
        chi = np.einsum("iig->g", b) * sqrt(len(inv)/len(b))
        first, second = cycle_states(mul, inv, chi)
        vector = witness_vector(trial, first, second)
        amplitudes[shape] = vector
        assert .16 - 1e-14 <= np.vdot(vector, vector).real < 1
        expected += vector[:, None, None] * left_exchange(b)
    np.testing.assert_allclose(actual, expected, atol=2e-14)

    # The failure probability cubes, including for unequal nonzero amplitudes.
    amplified = amplify(actual, 2)
    for shape, b in blocks.items():
        s = left_exchange(b)
        prob = np.linalg.norm(amplitudes[shape])**2
        value = np.linalg.norm(amplified @ s)**2 / len(b)**4
        np.testing.assert_allclose(1 - value, (1 - prob)**9, atol=1e-13)

    amplified = amplify(actual, 6)
    # The first output alone supplies a stabilized split pair. The adjoint
    # consumes the entire unknown spectator of the forward exchange.
    split = np.eye(len(inv))[mul[inv, :]].reshape(size, len(inv)) / sqrt(len(inv))
    erase = np.einsum("ax,zba,by->zxy", split.conj(), amplified.conj(), split,
                      optimize=True)
    cleaned = np.einsum("zxa,zaby->xby", erase, amplified.reshape(len(erase), len(inv),
                                                                 len(inv), size))
    np.testing.assert_allclose(cleaned.reshape(size, size),
                               sum(left_exchange(b) for b in blocks.values()), atol=3e-13)
    one_sided = {shape: calibrated(amplified, mul, b) for shape, b in blocks.items()}
    np.testing.assert_allclose(decode(n, one_sided), reference(n), atol=3e-13)


def test_purity_on_unknown_banks_and_classical_limit():
    mul, inv = group_tables(3)
    blocks = fourier_blocks(3)
    size = len(inv)
    rng = np.random.default_rng(917)

    def random_isometry(rows, columns):
        shape = (rows, columns)
        return np.linalg.qr(rng.normal(size=shape) + 1j*rng.normal(size=shape))[0]

    dense = random_isometry(10, size).reshape(5, 2, size)
    classical = np.zeros((5, 2, size), dtype=complex)
    classical.reshape(10, size)[rng.choice(10, size, replace=False), np.arange(size)] = (
        np.exp(1j*rng.normal(size=size)))
    mixed = np.einsum("ij,kl,jlg->ikg", random_isometry(5, 5), random_isometry(2, 2),
                      classical)

    # Perfect separation in genuinely unrelated left and right coordinates.
    both = sum(map(len, blocks.values()))
    separated = np.zeros((both, both, size), dtype=complex)
    pos = 0
    for b in blocks.values():
        end = pos + len(b)
        separated[pos:end, pos:end] = b
        pos = end
    unmapped = np.einsum("ij,kl,jlg->ikg", random_isometry(both, both),
                         random_isometry(both, both), separated)
    for encoder in (dense, classical, mixed, unmapped):
        trial = bank_trial(encoder)
        for b in blocks.values():
            chi = np.einsum("iig->g", b) * sqrt(size/len(b))
            first, second = cycle_states(mul, inv, chi)
            score = witness_vector(trial[None, :, :], first, second)[0]
            np.testing.assert_allclose(score, bank_purity(encoder, b), atol=1e-13)
            if encoder is classical or encoder is mixed:
                assert score.real <= 1/len(b) + 1e-13
            if encoder is unmapped:
                np.testing.assert_allclose(score, 1, atol=1e-13)
