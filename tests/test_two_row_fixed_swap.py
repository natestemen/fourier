"""End-to-end two-row verification against independently transported axes."""
from math import sqrt

import numpy as np
import pytest
from scipy.linalg import block_diag

from experiments.mixed_spin import shifted_content, shifted_ops, shifted_words
from experiments.rectangle_spin import frame, volume
from experiments.spin_phase import gamma
from experiments.square_frame import gram
from experiments.two_row_fixed_swap import aligned_decoder, fixed_swap


def close(a, b):
    np.testing.assert_allclose(a, b, atol=4e-11, rtol=0)


def direct_axes(q):
    # Start from the last corner on each tableau, walk the axis to every
    # position, then compute orientation from the full Clifford volume.
    spin, w = gamma(2*q), gamma(2)
    c = q-2
    words = shifted_words((q+1, q-1))
    b = np.linalg.cholesky(frame(2, c) if c else gram(2))
    chi = np.kron(volume(spin), volume(w))
    blocks = []
    for word in words:
        x = shifted_content(word, -1)
        axis = np.einsum("i,iab->ab", b[(x-c)//2], w)
        block = np.kron(np.eye(len(spin[0])), axis)
        if c:
            block -= (1j*c/sqrt(x*(x+1)))*np.kron(spin[-1], np.eye(2)) @ chi
        blocks.append(block)
    raw = [block_diag(*blocks)]
    for g in reversed(shifted_ops((q+1, q-1))):
        t = np.kron(g, np.eye(2))
        raw.append(t @ raw[-1] @ t)
    raw.reverse()
    if not c:
        return raw
    orientation = volume(raw) @ np.kron(np.eye(len(words)), chi)
    return [orientation @ a for a in raw]


@pytest.mark.parametrize("q", [2, 3, 4])
def test_streaming_alignment_recovers_every_axis(q):
    decode = aligned_decoder(q)
    close(decode.conj().T @ decode, np.eye(len(decode)))
    copies = np.eye(len(shifted_words((q+1, q-1))))
    for a, d in zip(gamma(2*q), direct_axes(q), strict=True):
        bare = np.kron(copies, np.kron(a, np.eye(2)))
        close(bare @ decode, decode @ d)


@pytest.mark.parametrize("q", [2, 3])
def test_streaming_full_swap_with_absolute_phase(q):
    actual = fixed_swap(q)
    expected = parity = np.eye(len(actual))
    for a, d in zip(gamma(2*q), direct_axes(q), strict=True):
        pair = np.kron(a.conj(), d)
        expected = (expected+1j*pair @ expected)/sqrt(2)
        parity = pair @ parity
    expected = (expected+1j*(-1)**q*parity @ expected)/sqrt(2)
    close(actual, expected)
    close(actual.conj().T @ actual, np.eye(len(actual)))
