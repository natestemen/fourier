"""Independent checks of the non-square correction and the parity mode."""
from math import sqrt

import numpy as np
import pytest

from experiments.rectangle_spin import (
    frame, local_block, mode_data, rectangle_isotype, rectangle_system, volume,
)
from experiments.spin_phase import blade, gamma, spin_lifts


def close(a, b):
    np.testing.assert_allclose(a, b, atol=3e-11, rtol=0)


@pytest.mark.parametrize("m", [2, 4, 6, 8])
def test_conjugate_lift_for_both_parities(m):
    axes = gamma(m)
    odd = blade(axes, sum(1 << i for i in range(0, m, 2)))
    change = np.eye(len(odd)) if m % 4 else volume(axes)
    for s, y in zip(spin_lifts(axes), spin_lifts(axes.conj()), strict=True):
        close(odd @ s, s.conj() @ odd)
        close(change @ s.conj(), y @ change)


@pytest.mark.parametrize("c", [1, 2, 5, 14, 101])
def test_rectangular_frame_spectrum_and_tip(c):
    for p in (2, 4, 8, 16, 32):
        g = frame(p, c)
        assert np.linalg.eigvalsh(g).min() >= 1/(4*p*(p+1)*(c+2*p+1))
        _, h, _, parity = mode_data(p, c)
        close(h, np.arange(1, 2*p, 2))
        assert parity == p*c
    for x, y in [(c, c-1), (c, c+2), (c+6, c), (c+10, c+12), (c+4, c+30)]:
        t, d = local_block(c, x, y)
        close(d @ d, np.eye(len(d)))
        close(t @ t, np.eye(len(d)))
        close(d @ t @ d @ t + t @ d @ t @ d, np.zeros_like(d))


def test_orientation_and_rectangular_residual():
    raw, ts, e, axes = rectangle_system()
    close(e, e.conj().T)
    close(e @ e, np.eye(80))
    close(e, np.kron(e[::2, ::2], np.eye(2)))
    close(np.linalg.eigvalsh(e), np.repeat([-1, 1], 40))
    for i, a in enumerate(axes):
        close(a, a.conj().T)
        close(a @ a, np.eye(80))
        for b in axes[:i]:
            close(a @ b + b @ a, np.zeros_like(a))
        for j, t in enumerate(ts):
            close(t @ a @ t, axes[i + (i == j) - (i == j+1)])
    for family, target in [(raw, e), (axes, np.eye(80))]:
        jm = np.zeros_like(e)
        for spin, t in zip(spin_lifts(family), ts, strict=True):
            z = spin @ t
            jm = z + z @ jm @ z
        close(jm, target)


def test_orientation_from_raw_joint_signs_and_explicit_parities():
    raw, _, e, _ = rectangle_system()
    a = gamma(6)
    chi = np.kron(np.eye(5), np.kron(volume(a), volume(gamma(2))))
    explicit = np.kron(volume(a).conj(), chi)
    # Check each commutator on the full space and multiply
    # the full ordered pairs with no corrected-axis calls.
    raw_parity = np.eye(len(explicit))
    for x, d in zip(a, raw, strict=True):
        pair = np.kron(x.conj(), d)
        close(explicit @ pair, pair @ explicit)
        raw_parity = raw_parity @ pair
    close(raw_parity @ explicit, np.kron(np.eye(8), e))


def test_rectangular_collective_transfer_entire_isotype():
    _, ts, _, axes = rectangle_system()
    v = rectangle_isotype(ts)
    assert v.shape == (320, 20)
    pairs = tuple(np.kron(a.conj(), d) for a, d in zip(gamma(6), axes, strict=True))
    extended = np.kron(v, np.eye(2))
    h = sum(pairs)
    energies = np.linalg.eigvalsh(extended.conj().T @ h @ extended)
    close(energies, np.repeat([-4, -2, 0, 6], 10))
    # Construct the turn for both uses. m=6 requires
    # the opposite sign in the parity exponential compared with m=4.
    _, _, vdir, _ = mode_data(2, 1)
    flip = np.einsum("i,iab->ab", vdir[:, 0], gamma(2))
    pair = (flip @ gamma(2)[0])/sqrt(2)
    state = np.einsum("ai,wb->awbi", v, pair).reshape(640, -1)
    turn = parity = np.eye(640)
    for z in pairs:
        turn = (turn + 1j*z @ turn)/sqrt(2)
        parity = z @ parity
    turn = (turn - 1j*parity @ turn)/sqrt(2)
    state = turn @ state
    state = state.reshape(320, 2, 2, 20).swapaxes(1, 2).reshape(640, -1)
    close(h @ state, 6*state)
    flat = state.reshape(1280, 20)
    close(flat.conj().T @ flat, np.eye(20))

    # Insert the new spin and erase the fixed Bell pair on Y,A.
    # Using all four initial copies makes the remaining map square.
    # Three imaginary axes is odd, so conjugate by the complementary blade.
    idle = blade(gamma(6), 0b010101)/sqrt(8)
    for a in gamma(6):
        close(a.conj() @ idle, idle @ a)
    output = np.einsum("ya,yjzk,akbi->jbiz", idle.conj(),
                       turn.reshape(8, 80, 8, 80), state.reshape(8, 80, 2, 20),
                       optimize=True).reshape(160, 160)
    close(output.conj().T @ output, np.eye(160))
    for s, t in zip(spin_lifts(gamma(6)), ts, strict=True):
        action = np.kron(s.conj(), t)
        original = v.conj().T @ action[::2, ::2] @ v
        close((action @ state).reshape(1280, 20), flat @ original)
        close(np.kron(t, np.eye(2)) @ output, output @ np.kron(original, s.conj()))
