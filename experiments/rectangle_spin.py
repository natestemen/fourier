"""Terminal Clifford correction for a strict double staircase with nonzero tip.

Only the 2 by 3 system is built in full. The public mode matrix and
two-order local checks are independent of the carrier dimensions.
"""
from fractions import Fraction
from math import prod, sqrt

import numpy as np
from scipy.linalg import block_diag

from .mixed_spin import double_staircase, shifted_content, shifted_ops, shifted_words
from .spin_phase import blade, gamma, spin_lifts


def frame(p, c):
    if any(type(i) is not int or i < 1 for i in (p, c)):
        raise ValueError("positive height and positive excess width required")
    x = c+2*np.arange(p, dtype=float)
    a = x*(x+1)/2
    sums = np.add.outer(a, a)
    return (sums-c*c)/(sums-np.subtract.outer(a, a)**2)


def mode_data(p, c):
    """Ordinary axes and the extra parity frequency from shifted hook ratios."""
    b = np.linalg.cholesky(frame(p, c))
    lengths = range(c+1, c+2*p, 2)
    mass = [a*prod(Fraction((a-1-y)*(a+y), (a-y)*(a-1+y))
                   for y in lengths if a != y) for a in lengths]
    parity_rate = sum(r*Fraction(c*c, a*(a-1)) for r, a in zip(mass, lengths, strict=True))
    rates, vectors = np.linalg.eigh(b.T @ np.diag(np.array(mass, float)) @ b)
    return b, rates, vectors, parity_rate


def volume(axes):
    m = len(axes)
    return (1j**(m//2))*blade(axes, (1 << m)-1)


def local_block(c, x, y):
    """Last and penultimate contents, using either two legal orders or one domino."""
    if x < c or (x-c) % 2 or x == y:
        raise ValueError("invalid last corner")
    domino = (x, y) == (c, c-1)
    if not domino and (y < c or (y-c) % 2):
        raise ValueError("invalid previous corner")
    u, v = gamma(2)
    r, s = sqrt(x*(x+1)/2), sqrt(y*(y+1)/2)
    chi = np.kron(volume((u, v)), volume((u, v)))

    def axis(z, row):
        return (np.kron(np.eye(2), row[0]*u+row[1]*v)
                -1j*c/(sqrt(2)*z)*np.kron(v, np.eye(2)) @ chi)

    g = np.kron((r*v-s*u)/(r*r-s*s), np.eye(2))
    if domino:
        return g, axis(r, [sqrt(1-c*c/(2*r*r)), 0])
    a = np.array([r*r, s*s])
    sums = np.add.outer(a, a)
    b = np.linalg.cholesky((sums-c*c)/(sums-np.subtract.outer(a, a)**2))
    off = np.kron((v-u)*sqrt((1-(a.sum()/(a[0]-a[1])**2))/2), np.eye(2))
    h = np.kron((s*v-r*u)/(s*s-r*r), np.eye(2))
    return np.block([[g, off], [off, h]]), block_diag(axis(r, b[0]), axis(s, b[1]))


def rectangle_system():
    """Return raw axes, shifted lifts, sign correction and corrected axes."""
    p, c, m = 2, 1, 6
    shape = double_staircase(p, p+c)
    b = np.linalg.cholesky(frame(p, c))
    spin, aux = gamma(m), gamma(p)
    chi = np.kron(volume(spin), volume(aux))
    blocks = []
    for t in shifted_words(shape):
        x = shifted_content(t, -1)
        v = np.einsum("i,iab->ab", b[(x-c)//2], aux)
        blocks.append(np.kron(np.eye(8), v)
                      -1j*c/sqrt(x*(x+1))*np.kron(spin[-1], np.eye(2)) @ chi)
    ts = tuple(np.kron(t, np.eye(2)) for t in shifted_ops(shape))
    raw = [block_diag(*blocks)]
    for t in reversed(ts):
        raw.append(t @ raw[-1] @ t)
    raw = tuple(reversed(raw))
    sign = volume(raw) @ np.kron(np.eye(len(blocks)), chi)
    return raw, ts, sign, tuple(sign @ d for d in raw)


def rectangle_isotype(ts):
    """Restrict to (3,3) by ordinary class sum and the last JM eigenvalue."""
    # The spin lift is conjugate. Drop the spectator until after compression.
    jm = total = np.zeros((320, 320), complex)
    for s, t in zip(spin_lifts(gamma(6)), ts, strict=True):
        g = np.kron(s.conj(), t[::2, ::2])
        jm = g + g @ jm @ g
        total = total+jm
    # Class sum 3 is shared with (4,1,1), whose last contents are 3 and -2.
    vals, vecs = np.linalg.eigh(total+20*jm)
    return vecs[:, abs(vals-23) < 1e-8]
