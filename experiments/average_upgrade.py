"""Small matrices for the one-index test and smooth spin clipping."""

from itertools import product
from math import exp, log
import numpy as np
from scipy.linalg import expm
from scipy.special import betainc

if __package__:
    from .square_batch import coefficient
    from .streaming_induction import fourier_basis, tableaux
else:
    from square_batch import coefficient
    from streaming_induction import fourier_basis, tableaux


def split_gram(n, error):
    """The Bell split contracts one arbitrary coherent decoder error."""
    labels = fourier_basis(n)
    indices = {key: j for j, key in enumerate(labels)}
    m = len(labels)
    split = np.zeros((m, m, m))
    pulled = np.zeros((m, m), dtype=complex)
    for j, (shape, p, q) in enumerate(labels):
        ts = tableaux(shape)
        for t in ts:
            split[indices[shape, p, t], indices[shape, q, t], j] = 1/np.sqrt(len(ts))
        for other in ts:
            pulled[indices[shape, other, q], j] = sum(
                np.vdot(error[:, indices[shape, other, t]], error[:, indices[shape, p, t]])
                for t in ts)/len(ts)
    actual = np.einsum("aj,jkl->akl", error, split, optimize=True).reshape(-1, m)
    return actual.conj().T @ actual, pulled


def legal(x):
    """A legal subset is a prefix in each maximal consecutive chain."""
    return [z for z in range(1 << len(x))
            if all(x[j+1]-x[j] > 1 or ((z >> j+1) & 1) <= ((z >> j) & 1)
                   for j in range(len(x)-1))]


def clipped(x, z, i, cutoff, order):
    value = coefficient(x, z, i)
    if value <= cutoff:
        return value
    v = log(value/cutoff)
    if v >= 1:
        return 0.
    return value*betainc(order+1, order+1, 1-v)


def terms(x, cutoff, order):
    size = 1 << len(x)
    ops = np.zeros((len(x), size, size))
    for i, z in product(range(len(x)), range(size)):
        ops[i, z ^ (1 << i), z] = clipped(x, z, i, cutoff, order)
    return ops


def nested_values(x, sequence, cutoff, order):
    """Independent diagonal recurrence for a selected nested commutator."""
    values = np.ones(1 << len(x))
    mask = 0
    bits = np.arange(len(values))
    for index, i in enumerate(sequence):
        f = np.array([clipped(x, z, i, cutoff, order) for z in bits])
        if not index:
            values = f
        else:
            values = (f[bits ^ mask]-f)*values-(values[bits ^ (1 << i)]-values)*f
        mask ^= 1 << i
    result = np.zeros((len(bits), len(bits)))
    result[bits ^ mask, bits] = values
    return result


def cutoff_error(x, cutoff, order=4):
    """Compare true and clipped dynamics on the legal subspace."""
    ids = legal(x)
    true = terms(x, len(x)+1, order).sum(axis=0)[np.ix_(ids, ids)]
    approx = terms(x, cutoff, order).sum(axis=0)[np.ix_(ids, ids)]
    t = np.pi/2
    delta = expm(1j*t*true)-expm(1j*t*approx)
    scale = np.sqrt(len(ids))
    return (np.linalg.norm(delta)/scale,
            t*np.linalg.norm(true-approx)/scale, np.linalg.norm(delta, 2))
