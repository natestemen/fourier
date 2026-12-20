"""Check the two-row circuit and the orientation sign independently."""
from fractions import Fraction
from math import sqrt

import numpy as np
import pytest
from scipy.linalg import block_diag

from experiments.mixed_spin import shifted_content, shifted_ops, shifted_words
from experiments.rectangle_spin import frame, rectangle_isotype, rectangle_system, volume
from experiments.spin_phase import gamma
from experiments.square_frame import gram
from experiments.square_spin import collective, mirror


def close(a, b):
    np.testing.assert_allclose(a, b, atol=4e-11, rtol=0)


def diagonal_volume(q):
    axes = gamma(2*q)
    return block_diag(*[1j*axes[0] @ axes[t.index((1, 1))]
                        for t in shifted_words((q+1, q-1))])


def test_orientation_sign_at_eight_letters():
    # Build only the shifted spin representation and spectator at q=4.
    axes, aux = gamma(8), gamma(2)
    b = np.linalg.cholesky(frame(2, 2))
    chi = np.kron(volume(axes), volume(aux))
    blocks = []
    for t in shifted_words((5, 3)):
        x = shifted_content(t, -1)
        g = np.einsum("i,iab->ab", b[(x-2)//2], aux)
        blocks.append(np.kron(np.eye(16), g)
                      -2j/sqrt(x*(x+1))*np.kron(axes[-1], np.eye(2)) @ chi)
    raw = [block_diag(*blocks)]
    for t in reversed(shifted_ops((5, 3))):
        s = np.kron(t, np.eye(2))
        raw.append(s @ raw[-1] @ s)
    e = volume(raw[::-1]) @ np.kron(np.eye(14), chi)
    close(e, np.kron(diagonal_volume(4), np.eye(2)))


@pytest.mark.parametrize("q", [2, 3])
def test_two_row_swap_on_the_complete_isotype(q):
    m = 2*q
    axes = gamma(m)
    aux = gamma(2)
    words = shifted_words((q+1, q-1))
    if q == 2:
        raw, _ = mirror()
        action, _, turn = collective()
        jm = total = np.zeros_like(action[0])
        for s in action:
            jm = s + s @ jm @ s
            total = total + jm
        vals, vecs = np.linalg.eigh(total)
        source = vecs[:, abs(vals) < 1e-8]
        b = np.linalg.cholesky(gram(2))
    else:
        raw, ts, _, corrected = rectangle_system()
        source = np.kron(rectangle_isotype(ts), np.eye(2))
        pairs = [np.kron(a.conj(), z) for a, z in zip(axes, corrected, strict=True)]
        turn = parity = np.eye(len(pairs[0]))
        for z in pairs:
            turn = (turn+1j*z @ turn)/sqrt(2)
            parity = z @ parity
        turn = (turn-1j*parity @ turn)/sqrt(2)
        b = np.linalg.cholesky(frame(2, q-2))
    e = diagonal_volume(q)
    pi = np.kron(np.eye(len(words)), volume(axes))
    close(volume(raw) @ np.kron(pi, volume(aux)), np.kron(e, np.eye(2)))
    law = np.array([sum(shifted_content(t, -1) == x for t in words)
                    for x in (q-2, q)])/len(words)
    u = sqrt(m)*(law @ b)
    close(u @ u, 1)
    close(m*(b.T @ np.diag(law) @ b) @ u, u)
    w1 = np.einsum("i,iab->ab", u, aux)
    z1 = np.kron(sum(axes).conj()/sqrt(m),
                 np.kron(e if q > 2 else np.eye(len(e)), w1))
    p = np.kron(volume(axes).conj(), np.kron(e @ pi, volume(aux)))
    z2 = p @ z1
    close(z2, z2.conj().T)
    assert source.shape[1] == 8*len(words)
    out = np.eye(len(p))
    for z, coeff in [(z1, 1), (z2, 3), (p, 2*(q-2)+(-1)**q)]:
        theta = coeff*np.pi/4
        out = np.cos(theta)*out + 1j*np.sin(theta)*(z @ out)
    close(out @ source, turn @ source)
    # The full-space requirement would be stronger.
    assert np.linalg.norm(out-turn) > 1


@pytest.mark.parametrize("q", range(2, 10))
def test_signed_chain_sum(q):
    def chain(a):
        weight = Fraction(0)
        for t in shifted_words((q+1, q-1)):
            if shifted_content(t, -1) != q or t.index((1, 1))+1 <= a:
                continue
            squares = [(j-i)*(j-i+1)//2 for i, j in t]
            w = Fraction(1)
            for j in range(1, 2*q):
                if j != a:
                    w /= squares[j]-squares[j-1]
            weight += w
        return weight

    assert chain(q) > 0
    assert chain(q-1) == -chain(q)
    assert chain(q+1) == 0
