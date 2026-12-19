"""Independent checks of the mirror, its odd modes and copy replacement."""
from math import sqrt

import numpy as np
import pytest

from experiments.mixed_spin import (
    double_staircase, shifted_content, shifted_dimension, shifted_ops,
    shifted_words, spin_generators,
)
from experiments.spin_phase import gamma, signed_swap, spin_lifts, staircase, young_generator
from experiments.square_spin import (
    collective, corner_law, frequencies, mirror, register_swap, square_bridge,
)


def close(a, b):
    np.testing.assert_allclose(a, b, atol=2e-11, rtol=0)


@pytest.mark.parametrize("p", [2, 4, 6, 8, 12, 32, 64])
def test_odd_modes_from_shifted_hook_lengths(p):
    assert sum(corner_law(p)) == 1
    if p <= 12:
        shape = double_staircase(p, p)
        for j, weight in enumerate(reversed(corner_law(p))):
            sub = list(shape)
            sub[j] -= 1
            assert shifted_dimension(tuple(filter(None, sub))) == weight * shifted_dimension(shape)
    close(frequencies(p)[1], np.arange(1, 2*p, 2))


def test_second_clifford_action_and_residual_square():
    axes, gens = mirror()
    eye = np.eye(len(gens[0]))
    for i, x in enumerate(axes):
        close(x @ x, eye)
        close(x, x.conj().T)
        for y in axes[:i]:
            close(x @ y + y @ x, 0*eye)
        for j, t in enumerate(gens):
            close(t @ x @ t, axes[i + (i == j) - (i == j+1)])
    residual = [a @ b for a, b in zip(spin_lifts(axes), gens, strict=True)]
    jm = 0*eye
    for j, z in enumerate(residual):
        close(z @ z, eye)
        close(z, z.conj().T)
        for x in axes:
            close(z @ x, x @ z)
        if j:
            y = residual[j-1]
            close(z @ y @ z, y @ z @ y)
        jm = z + z @ jm @ z
    close(jm, 0*eye)


@pytest.mark.parametrize("p", [2, 4, 6, 8])
def test_transfer_on_the_two_copy_factors(p):
    axes, move = register_swap(p)
    w = len(axes[0])
    for j, axis in enumerate(axes):
        close(move @ np.kron(np.eye(w), axis) @ move.conj().T,
              (-1)**j*np.kron(axis.conj(), np.eye(w)))
    # Verify both sign conversions on a physical fresh pair.
    transform = np.eye(w)
    for family, signs in [(gamma(p), np.arange(p) % 2),
                          (axes, np.arange(p) % 2)]:
        for axis, active in zip(family, signs ^ (sum(signs) % 2), strict=True):
            if active:
                transform = axis @ transform
    fresh = transform.reshape(-1)/sqrt(w)
    for j, axis in enumerate(axes):
        close(np.kron(axis, axis) @ fresh, (-1)**j * fresh)


def test_full_spin_swap_and_terminal_projection():
    action, _, turn = collective()
    mirror_axes, _ = mirror()
    for a, d in zip(gamma(4), mirror_axes, strict=True):
        x, y = np.kron(a.conj(), np.eye(16)), np.kron(np.eye(4), d)
        close(turn @ x, y @ turn)
        close(turn @ y, x @ turn)
    # An odd-axis blade changes the complete basic lift to its conjugate.
    change = gamma(4)[0] @ gamma(4)[2]
    for s in spin_generators(4):
        close(change @ s, s.conj() @ change)
    # Restrict only A x V_beta to the square before adjoining W.
    jm = np.zeros((32, 32), complex)
    for op in action:
        s = op[::2, ::2]
        jm = s + s @ jm @ s
    vals, vecs = np.linalg.eigh(jm)
    e = vecs[:, np.abs(vals) < 1e-8]
    assert e.shape == (32, 8)
    for i, probability in enumerate(corner_law(2)):
        diag = [int(shifted_content(t, -1) == 2*i) for t in shifted_words((3, 1))]
        proj = np.kron(np.diag(diag), np.eye(4))
        image = np.kron(gamma(4)[-1].conj(), proj) @ e
        logical = (e.conj().T @ image) / float(probability)
        close(image, np.kron(np.eye(4), proj) @ e @ logical)


def test_collective_replacement_and_spin_insertion_on_physical_registers():
    action, pairs, turn = collective()
    h = sum(pairs)
    # On four letters the zero eigenspace of the class sum is precisely (2,2).
    jm = central = np.zeros((32, 32), complex)
    for s in action:
        bare = s[::2, ::2]
        jm = bare + bare @ jm @ bare
        central = central + jm
        close(turn @ s, s @ turn)
    vals, vecs = np.linalg.eigh(central)
    square = vecs[:, np.abs(vals) < 1e-8]
    assert square.shape == (32, 8)
    extended = np.kron(square, np.eye(2))
    close(np.linalg.eigvalsh(extended.conj().T @ h @ extended), np.repeat([-4, -2, 2, 4], 4))
    # Prepare a pair stabilized by the signed matching axes on both halves.
    # X un-conjugates the Pauli axes, then flip changes the second sign.
    _, _, v = frequencies(2)
    flip = np.einsum("i,iab->ab", v[:, 0], gamma(2))
    phi = (flip @ gamma(2)[0]).reshape(-1)/sqrt(2)
    # Registers ordered as A, shifted, W, W'. Test the
    # entire isotype including coherent arbitrary copy states.
    state = np.kron(square, phi[:, None])
    state = np.kron(turn, np.eye(2)) @ state
    state = state.reshape(32, 2, 2, -1).swapaxes(1, 2).reshape(128, -1)
    close(state.conj().T @ state, np.eye(8))
    for pair in pairs:
        close(np.kron(pair, np.eye(2)) @ state, state)
    for s in action:
        close(np.kron(s, np.eye(2)) @ state, state @ (square.conj().T @ s[::2, ::2] @ square))

    # Move the supplied spin Y to the front, apply parity and reuse U.
    # Output order Y, A, shifted, W, W'. The other spin A is idle.
    d = 4
    parity = np.diag([1, -1, -1, 1])
    before = np.kron(state, parity).reshape(d, 16, 2, d, -1)
    result = turn @ before.transpose(3, 1, 0, 2, 4).reshape(64, -1)
    result = result.reshape(d, 16, d, 2, -1).swapaxes(1, 2).reshape(512, -1)
    close(result.conj().T @ result, np.eye(8*d))
    for a in gamma(4):
        stabilizer = np.kron(np.kron(a.conj(), a.conj()), np.eye(32))
        close(stabilizer @ result, result)
    for s, t, basic in zip(action, shifted_ops((3, 1)), spin_generators(4), strict=True):
        target = np.kron(np.eye(d*d), np.kron(t, np.eye(4)))
        source = np.kron(square.conj().T @ s[::2, ::2] @ square, basic.conj())
        close(target @ result, result @ source)


@pytest.mark.parametrize("seed", [5, 17])
def test_complete_square_exterior_converter_through_one_staircase_map(seed):
    bridge = square_bridge(seed)
    close(bridge.conj().T @ bridge, np.eye(32))
    for i in range(3):
        source = np.kron(young_generator((2, 2), i+1), signed_swap(4, i))
        target = young_generator(staircase(3), i+1)
        acted = np.einsum("uv,vwi->uwi", target, bridge.reshape(16, 128, 32))
        close(acted.reshape(bridge.shape), bridge @ source)


def test_bad_sizes():
    with pytest.raises(ValueError):
        corner_law(0)
    with pytest.raises(ValueError):
        register_swap(3)
    with pytest.raises(ValueError):
        mirror(4)
