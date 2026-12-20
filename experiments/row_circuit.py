"""Small top-sector reference for the joint row graph in row-inverse.md.

Build one shifted path on the residual sites explicitly. Represent the
penultimate count in polar coordinates, so the joint column is the
positive square root of its Gram. This keeps the tests independent
of how the penultimate weight space is stored.
"""
from itertools import product
from math import prod, sqrt

import numpy as np

from .mixed_spin import double_staircase, shifted_content, shifted_words
from .spin_phase import gamma


def matrix_unit(h, length, i, j, spin, odd):
    """Residual color generator in the ambient tensor, with optional blade."""
    words = tuple(product(range(h), repeat=length))
    n = len(spin[0])
    eye = np.eye(n)
    out = np.zeros((len(words), n, len(words), n), complex)
    for a, word in enumerate(words):
        for l, value in enumerate(word):
            if value == j:
                b = words.index(word[:l]+(i,)+word[l+1:])
                out[b, :, a, :] += spin[l] if odd else eye
    return out.reshape(n*len(words), -1)


def residual_path(h, w, spin):
    """Project by the old shifted JM squares on one residual path."""
    path = shifted_words(double_staircase(h, w-1))[0]
    words = tuple(product(range(h), repeat=len(path)))
    n = len(spin[0])
    frame = np.eye(n*len(words), dtype=complex)
    for j in range(1, len(path)):
        jm = np.zeros((len(words), n, len(words), n), complex)
        for i in range(j):
            for a, word in enumerate(words):
                swapped = list(word)
                swapped[i], swapped[j] = swapped[j], swapped[i]
                jm[words.index(tuple(swapped)), :, a, :] += spin[j]-spin[i]
        blocks = jm.reshape(n*len(words), -1) @ frame
        values, u = np.linalg.eigh(blocks.conj().T @ blocks)
        x = shifted_content(path, j)
        frame = frame @ u[:, abs(values-x*(x+1)) < 1e-7]
    return frame


def top_sector(h=2, w=3):
    """Return the scaled column, residual determinant basis and residual swap."""
    length = h*(w-1)
    if h not in (1, 2) or w < h+1 or length > 4:
        raise ValueError("tiny reference tensors only")
    spin = gamma(length+2)
    frame = residual_path(h, w, spin)
    n = frame.shape[1]
    eye = np.eye(n)
    b = h+w
    a, q = [], []
    det_test = np.zeros_like(eye, dtype=complex)
    for i in range(h):
        a.append([])
        q.append([])
        for j in range(h):
            for odd, dest in enumerate([a, q]):
                op = matrix_unit(h, length, j, i, spin, odd)
                block = frame.conj().T @ op @ frame
                dest[-1].append(block)
                if not odd:
                    diff = block - (w-1)*(i == j)*eye
                    det_test += diff.conj().T @ diff
    d = frame.conj().T @ np.kron(np.eye(h**length), sqrt(b)*spin[length]) @ frame
    off = np.kron(np.eye(h), d)-np.block(q)
    a = np.block(a)
    diag = b*np.eye(n*h)
    gram = np.block([[(diag-a)/h, off/sqrt(h*(b-1))],
                     [off/sqrt(h*(b-1)), (diag+a)/(b-1)]])
    spectrum, u = np.linalg.eigh(gram)
    if min(spectrum) < 1/(104*h)-1e-10 or max(spectrum) > 5+1e-10:
        raise ArithmeticError("scaled Gram bound failed")
    column = (u*np.sqrt(spectrum)) @ u.conj().T
    values, v = np.linalg.eigh(det_test)
    # j -> h swaps the two colors when h=2, i.e. complements the binary word.
    swap = np.kron(np.eye(h**length)[::-1], np.eye(len(spin[0])))
    g = frame.conj().T @ swap @ frame
    return column, v[:, abs(values) < 1e-7], g


def graph(column, h):
    """Address first, then even/odd, then color, then top-sector vector."""
    n = len(column)//(2*h)
    odd = np.vstack([np.zeros((h, h)), np.eye(h)])
    joint = np.kron(odd.T.reshape(-1, 1), np.eye(n))/sqrt(h)
    return np.hstack([np.kron(np.eye(h), column), -joint])


def source_resolvent(h, w, t):
    """Closed form for the odd address compression of (LL* - tI)^(-1)."""
    b = w+h
    s = b-1
    u = b-(s+h)*t/2
    delta = (h-s)*t/2
    lam = u*u-b-delta*delta-2*delta*(s-2*h)
    parts = range(b-2, b-2*h-1, -2)
    f = (prod(1+2*x/(lam-x*(x+1)) for x in parts)-1)/2
    g = (1+s*f/h)/lam
    n = s*((u-delta)*g-f/h)
    d = 1-2*delta*h*g
    return n/(n+d)


def zero_test_overlap(x, length):
    """Zero-register amplitude after a uniform-power walk test."""
    if not 0 <= x <= 1 or length < 1:
        raise ValueError("invalid singular value or register length")
    angle = 2*np.arcsin(x)
    return np.mean(np.exp(1j*angle*np.arange(length)))
