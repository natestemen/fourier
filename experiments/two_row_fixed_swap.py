"""Connect the streaming two-row converter to the physical fixed Clifford swap.

This is a dense reference including the conjugate phase and orientation. The
implementation uses no averaging over the symmetric group or hidden axes.
"""
from math import sqrt

import numpy as np
from scipy.linalg import block_diag

from .mixed_spin import shifted_words
from .rectangle_spin import mode_data, volume
from .spin_phase import blade, gamma
from .square_spin import frequencies
from .two_row_converter import converter


def aligned_decoder(q):
    """Unitary from V_beta x W to ordinary R, explicit basic spin and work."""
    if type(q) is not int or q not in (2, 3, 4):
        raise ValueError("dense decoder reference is for widths 2 through 4")
    m = 2*q
    spin, w = gamma(m), gamma(2)
    words = shifted_words((q+1, q-1))
    count = len(words)
    pi = volume(spin)
    phase = (np.eye(len(pi))+1j*pi)/sqrt(2)
    # Convert S to the difference lift of the streaming construction.
    br = converter((q, q)) @ np.kron(np.eye(count), phase)
    o = block_diag(*[1j*spin[0] @ spin[t.index((1, 1))] for t in words])
    pi_t = np.kron(np.eye(count), pi)
    xi_1 = br @ np.kron(np.eye(count), sum(spin)/sqrt(m)) @ br.conj().T
    pi_xi = o @ pi_t @ br @ pi_t @ br.conj().T
    xi = (xi_1, -1j*xi_1 @ pi_xi)
    b, _, directions = frequencies(2) if q == 2 else mode_data(2, q-2)[:3]
    f = b @ directions
    directions *= np.sign([f[0, 0], f[1, 1]-f[0, 1]])
    public = np.einsum("ji,jab->iab", directions, w)
    small_swap = sum(np.kron(blade(xi, mask), blade(public, mask).conj().T)
                     for mask in range(4))/2
    ident = np.eye(len(o))
    e = o if q > 2 else ident
    align = small_swap @ (np.kron(ident+e, np.eye(2))+np.kron(ident-e, volume(w)))/2
    return np.kron(br.conj().T, np.eye(2)) @ align


def fixed_swap(q):
    """All inputs, with spectator, in order explicit A, shifted X, W."""
    if q not in (2, 3):
        raise ValueError("full matrix reference is for widths 2 and 3")
    spin = gamma(2*q)
    decoder = aligned_decoder(q)
    mult = len(shifted_words((q+1, q-1)))
    decode = np.kron(np.eye(len(spin[0])), decoder)
    unitary = parity = np.eye(len(decode))
    for a in spin:
        pair = np.kron(a.conj(), np.kron(np.eye(mult), np.kron(a, np.eye(2))))
        unitary = (unitary+1j*pair @ unitary)/sqrt(2)
        parity = pair @ parity
    unitary = (unitary+1j*(-1)**q*parity @ unitary)/sqrt(2)
    return decode.conj().T @ unitary @ decode
