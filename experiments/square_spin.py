"""Small-matrix checks for the second Clifford action on a shifted square.

This is a dense mathematical reference, not a fast basis converter. See
docs/qft/spin/square-spin.md for the conditional circuit and its inputs.
"""
from fractions import Fraction
from math import prod, sqrt

import numpy as np

from .mixed_spin import (
    double_staircase, intertwiner, ordinary_copies, pad_shifted, pad_spin,
    shifted_content, shifted_ops, shifted_words, staircase_source, tableaux,
)
from .spin_phase import gamma, spin_bell, spin_lifts, staircase
from .square_frame import gram


def corner_law(p):
    """Shifted tableau down probabilities, ordered by increasing content."""
    if type(p) is not int or p <= 0:
        raise ValueError("positive square side required")
    lengths = range(1, 2*p, 2)
    return tuple(Fraction(a, p*p) * prod(
        Fraction((a-1-b)*(a+b), (a-b)*(a-1+b))
        for b in lengths if b != a) for a in lengths)


def frequencies(p):
    """Return a corner frame, its mode frequencies and orthonormal eigenvectors."""
    b = np.linalg.cholesky(gram(p))
    law = np.array(corner_law(p), float)
    rates, axes = np.linalg.eigh(p*p * b.T @ (law[:, None]*b))
    return b, rates, axes


def mirror(p=2):
    """D_i on shifted tableau, shifted spin, independent p-axis spin."""
    if p != 2:
        raise ValueError("dense mirror simulation is limited to the 2 by 2 square")
    shape = double_staircase(p, p)
    b, _, _ = frequencies(p)
    axes = gamma(p)
    last = np.einsum("ij,jab->iab", b, axes)
    blocks = [last[shifted_content(t, -1)//2] for t in shifted_words(shape)]
    d = 2**(p*p//2)
    # Insert the redundant shifted spin between tableau and new spin.
    terminal = np.einsum("ij,kl,iab->ikajlb", np.eye(len(blocks)), np.eye(d), blocks)
    ops = [terminal.reshape(len(blocks)*d*len(axes[0]), -1)]
    lifted = tuple(np.kron(t, np.eye(len(axes[0]))) for t in shifted_ops(shape))
    for t in reversed(lifted):
        ops.append(t @ ops[-1] @ t)
    return tuple(reversed(ops)), lifted


def collective(p=2):
    """Physical coupling H and corrected quarter turn U on A x V_beta x W."""
    ops, t = mirror(p)
    a = gamma(p*p)
    s = spin_lifts(a)
    action = tuple(np.kron(g.conj(), u) for g, u in zip(s, t, strict=True))
    pairs = [np.kron(x.conj(), y) for x, y in zip(a, ops, strict=True)]
    ident = np.eye(len(action[0]))
    turn, parity = ident, ident
    for pair in pairs:
        turn = (turn + 1j*pair @ turn)/sqrt(2)
        parity = pair @ parity
    return action, pairs, (turn + 1j*parity @ turn)/sqrt(2)


def register_swap(p):
    """EPR-syndrome test on abstract K and W spins at arbitrary small even p."""
    if p % 2 or not 2 <= p <= 8:
        raise ValueError("use an even test side between two and eight")
    _, rates, vecs = frequencies(p)
    axes = np.einsum("ji,jab->iab", vecs, gamma(p))
    w = len(axes[0])
    ident = np.eye(w*w)
    turn, parity = ident, ident
    for rate, axis in zip(rates, axes, strict=True):
        z = np.kron(axis.conj(), axis)
        a = np.pi*rate/4
        turn = np.cos(a)*turn + 1j*np.sin(a)*z @ turn
        parity = z @ parity
    return axes, (turn + 1j*parity @ turn)/sqrt(2)


def square_bridge(seed=5):
    """Full 2x2 exterior converter through the six-letter staircase.

    Construct only B_delta by averaging. Its copy gauge is random.
    The fourth axis ends the square, with one tail qubit on each spin.
    Return rows in ordinary staircase, copy, workspace order.
    """
    delta = staircase(3)
    bridge = intertwiner(staircase_source(3), ordinary_copies(delta, 8), seed)
    columns = [8*tableaux(delta).index(t+(1, 3)) for t in tableaux((2, 2))]
    enc = bridge.conj().T[:, columns].reshape(4, 2, 8, 2, 2)
    # All shifted prefixes are (3,1) in the same order as the smaller words.
    assert tuple(t[:4] for t in shifted_words(delta)) == shifted_words((3, 1))
    axes = gamma(4)
    parity = np.diag([1, -1, -1, 1])
    conjugate = axes[0] @ axes[2]
    # Zero on the explicit tail has negative parity.
    enc[:, 0] = np.einsum("ab,bvti->avti", parity @ conjugate, enc[:, 0])
    enc[:, 1] = np.einsum("ab,bvti->avti", conjugate, enc[:, 1])
    enc = enc.transpose(0, 2, 1, 3, 4).reshape(32, 4, 2)

    # Prepare W,W' and apply U to A,V,W. Then exchange W and W'.
    _, _, turn = collective()
    _, _, v = frequencies(2)
    flip = np.einsum("i,iab->ab", v[:, 0], gamma(2))
    pair = (flip @ gamma(2)[0])/sqrt(2)
    state = np.einsum("avi,wb->awbvi", enc, pair).reshape(64, -1)
    state = (turn @ state).reshape(4, 8, 2, 2, 4, 2).swapaxes(2, 3)
    # Supply Y and apply the same U to Y,V,W. Contract the known idle
    # Bell state on Y,A. The isometry test detects any amplitude loss.
    state = np.einsum("avwbti,cy->cvwabtiy", state, parity)
    state = (turn @ state.reshape(64, -1)).reshape(4, 8, 2, 4, 2, 4, 2, 4)
    idle = (axes[1] @ axes[3])/2
    shifted = np.einsum("ca,cvwabtiy->vwbtiy", idle.conj(), state).reshape(8, 16, 2, 4)

    # Feed X and the shifted carrier back through the initial staircase map.
    lifted = np.einsum("uv,vtpy->utpy", pad_shifted((3, 1), delta), shifted)
    masks = spin_bell(4).reshape(4, 4, 16)
    spin = np.einsum("ax,xyl->ayl", pad_spin(4, 6), masks)
    data = np.einsum("ayl,utpy->autpl", spin, lifted)
    return (bridge @ data.reshape(128, -1)).reshape(-1, 32)
