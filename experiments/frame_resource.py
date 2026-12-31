"""Small physical permutation registers for the two-cycle to four-cycle test.

The dense Young matrices below are used only as an independent verification.
The challenge, response test and four averages work in permutation coordinates.
"""
from itertools import permutations
from math import sqrt

import numpy as np

from .seed_both import reference
from .streaming_induction import partitions
from .strip_lift import tableaux


def group_tables(n):
    """Multiplication and inverse for lexicographically ordered permutations."""
    group = list(permutations(range(n)))
    number = {g: i for i, g in enumerate(group)}
    mul = np.array([[number[tuple(x[i] for i in y)] for y in group] for x in group])
    inv = np.array([number[tuple(np.argsort(g))] for g in group])
    return mul, inv


def fourier_blocks(n):
    """The b vectors ordered by Young indices in each shape."""
    f = reference(n)
    first = 0
    result = {}
    for part in partitions(n):
        shape = tuple(part)
        d = len(tableaux(shape))
        result[shape] = f[first:first + d*d].reshape(d, d, len(f))
        first += d*d
    return result


def cycle_states(mul, inv, chi):
    """Rows index the live pair, columns the reference pair."""
    size = len(inv)
    quotient = mul[:, inv]
    pair = chi[quotient] / size
    crossed = chi[mul[quotient[:, None, :, None], quotient[None, :, None, :]]]
    return np.kron(pair, pair), crossed.reshape(size**2, size**2) / size**2


def left_exchange(b):
    """Zero on sectors other than the specified pair of equal shapes."""
    size = b.shape[-1]
    matrix = np.einsum("kja,ilb,ijx,kly->abxy", b, b, b, b, optimize=True)
    return matrix.reshape(size**2, size**2)


def test_vector(trial, challenge, target):
    """Contract only on the live and reference pair, leaving arbitrary garbage."""
    return np.einsum("aij,js,is->a", trial, challenge, target.conj(), optimize=True)


def bank_purity(encoder, b):
    """Purity across first bank and left index versus second bank and right index."""
    first, second, _ = encoder.shape
    d = len(b)
    reshape = np.einsum("abg,ijg->aibj", encoder, b) / d
    weights = np.linalg.svd(reshape.reshape(first*d, second*d), compute_uv=False)**2
    return weights @ weights


def bank_trial(encoder):
    """Clean block from swapping the first output bank of two encoders."""
    size = encoder.shape[-1]
    block = np.einsum("cbx,ady,abi,cdj->xyij", encoder.conj(), encoder.conj(),
                      encoder, encoder, optimize=True)
    return block.reshape(size**2, size**2)


def regular_average(trial, mul, inv):
    """Four independent regular translations implemented as row/column shuffles."""
    size = len(inv)
    x, y = np.indices((size, size))
    block = trial
    # (inverse output action) B (input action), left roles exchanged.
    for left, first in ((True, True), (True, False), (False, True), (False, False)):
        total = np.zeros_like(block)
        for g in range(size):
            p = mul[g] if left else mul[:, inv[g]]
            one = (size*p[x] + y).ravel()
            two = (size*x + p[y]).ravel()
            before = one if first else two
            after = two if left == first else one
            total += block[:, after[:, None], before[None, :]]
        block = total / size
    return block


def amplify(block, rounds):
    """Good corner after repeated pi/3 amplification with a free output register."""
    z = np.exp(1j * np.pi / 3)
    matrix = block.reshape(-1, block.shape[-1])
    for _ in range(rounds):
        matrix = (2*z - 1)*matrix + (z - 1)**2 * matrix @ (matrix.conj().T @ matrix)
    return matrix.reshape(block.shape)


def calibrated(block, mul, b):
    """One-sided extraction after the split and two calls to a noisy exchange.

    The two spectator registers are left unobserved. Apply the class transform
    and the adjoint of the calibrated embedding only on their ideal ranges.
    """
    d, _, size = b.shape
    ring = np.einsum("iig->g", b) / sqrt(d)
    gate = block.reshape(len(block), size, size, size, size)
    split = np.eye(size)[mul] / sqrt(size)
    tagged = np.einsum("zabxy,xyg,a->zbg", gate, split, ring.conj(), optimize=True)
    calibration = b / sqrt(d)  # first index is the input
    out = np.einsum("wabxy,zxg,ty,ptb->pwzag", gate, tagged, calibration[0],
                    calibration.conj(), optimize=True)
    return out.reshape(d, -1, size)
