"""Recover the physical hidden axes using arbitrary mixed-spin gauges."""
from itertools import product
from math import sqrt

import numpy as np
import pytest

from experiments.mixed_spin import (
    double_staircase, intertwiner, shifted_ops, shifted_words, tableaux, young_generator,
)
from experiments.rectangle_spin import mode_data, rectangle_system, volume
from experiments.spin_phase import blade, gamma, spin_lifts
from experiments.square_spin import frequencies, mirror


def close(a, b):
    np.testing.assert_allclose(a, b, atol=5e-11, rtol=0)


def canonical_axes(q):
    """Two polynomial modes on the explicit product (q,q) times basic spin."""
    m = 2*q
    a = gamma(m)
    dim = len(tableaux((q, q)))
    z = [young_generator((q, q), k) for k in range(1, m)]

    def swap(r, s):
        v = np.eye(dim)
        for h in range(r+1, s):
            v = v @ z[h]
        return v.T @ z[r] @ v

    cubic = np.zeros((len(a[0])*dim,)*2, complex)
    for i in range(m):
        for j in range(i+1, m):
            for k in range(j+1, m):
                cycle = swap(i, j) @ swap(j, k)
                cubic += np.kron(cycle-cycle.T, a[i] @ a[j] @ a[k])
    return (np.kron(np.eye(dim), sum(a)/sqrt(m)),
            -sqrt(3/(m*(m*m-2*m+1-(q-2)**2)))*cubic)


@pytest.mark.parametrize("q, seed", list(product([2, 3], [7, 29])))
def test_arbitrary_gauge_restores_all_hidden_axes(q, seed):
    c, m = q-2, 2*q
    beta = double_staircase(2, q)
    if c:
        _, _, e, d = rectangle_system()
        b, _, directions, _ = mode_data(2, c)
    else:
        d, _ = mirror()
        e = np.eye(len(d[0]))
        b, _, directions = frequencies(2)
    f = b @ directions
    directions *= np.sign([f[0, 0], f[1, 1]-f[0, 1]])
    w = np.einsum("ji,jab->iab", directions, gamma(2))
    a = gamma(m)
    src = [np.kron(young_generator((q, q), i+1), s) for i, s in enumerate(spin_lifts(a))]
    converter = intertwiner(src, shifted_ops(beta), seed)
    xi = [converter @ p @ converter.conj().T for p in canonical_axes(q)]
    # The two-row shortcut uses only the first mode and the total parity,
    # with the same physical orientation formula even on the square.
    orientation = np.zeros_like(xi[0])
    for i, t in enumerate(shifted_words(beta)):
        rows = slice(i*len(a[0]), (i+1)*len(a[0]))
        orientation[rows, rows] = 1j*a[0] @ a[t.index((1, 1))]
    pi_t = np.kron(np.eye(len(shifted_words(beta))), volume(a))
    pi_b = np.kron(np.eye(len(tableaux((q, q)))), volume(a))
    pi_xi = orientation @ pi_t @ converter @ pi_b @ converter.conj().T
    close(volume(xi), pi_xi)
    close(xi[1], -1j*xi[0] @ pi_xi)
    swap = sum(np.kron(blade(xi, mask), blade(w, mask).conj().T)
               for mask in range(4))/2
    close(swap @ swap, np.eye(len(e)))
    parity = np.kron(np.eye(len(converter)), volume(gamma(2)))
    eye = np.eye(len(e))
    for sign in ([1, -1] if c else [1]):
        guess = sign*e
        control = (eye+guess+(eye-guess) @ parity)/2
        aligned = swap @ control
        for i, axis in enumerate(a):
            physical = converter @ np.kron(np.eye(len(tableaux((q, q)))), axis) @ converter.conj().T
            candidate = aligned.conj().T @ np.kron(physical, np.eye(2)) @ aligned
            expected = d[i] if sign == 1 else parity @ d[i] @ parity
            close(candidate, expected)
        if c:
            # The final candidate is the terminal axis. A row-order tableau
            # ends at the tip and gives a known calibration amplitude.
            last = next(i for i, t in enumerate(shifted_words(beta))
                        if t[-1][1]-t[-1][0] == c)
            rows = slice(16*last, 16*(last+1))
            m_axis = np.kron(np.eye(len(shifted_words(beta))), -1j*a[-1] @ volume(a))
            test = np.kron(m_axis, volume(gamma(2)))
            amplitude = (candidate @ test+test @ candidate) @ guess/2
            close(amplitude[rows, rows], sign*sqrt(c/(c+1))*np.eye(16))
