"""Small verification cases for the two arguments in docs/qft/reductions/robust-routing.md."""

from collections import Counter
from fractions import Fraction
from itertools import combinations, product
from math import cos, sin, sqrt

import numpy as np
import pytest


I, X, Y, Z = PAULIS = tuple(np.array(p, dtype=complex) for p in (
    [[1, 0], [0, 1]], [[0, 1], [1, 0]],
    [[0, -1j], [1j, 0]], [[1, 0], [0, -1]],
))


def tensor(factors):
    out = np.ones((1, 1))
    for factor in factors:
        out = np.kron(out, factor)
    return out


def pauli_matrix(word):
    return tensor(PAULIS[i] for i in word)


@pytest.mark.parametrize("r", [1, 2, 3])
def test_shifted_bilateral_average_is_target_line_projection(r):
    # Use a complex input and all Paulis, including Y, to test conjugation.
    size = 2**r
    rng = np.random.default_rng(11 + r)
    a = rng.normal(size=(size, size)) + 1j*rng.normal(size=(size, size))
    for s in range(r):
        rows = [((i << s) | (i >> (r-s))) % size for i in range(size)]
        shift = np.eye(size)[:, rows]
        target = shift / sqrt(size)
        data = a / np.linalg.norm(a)
        amplitude = np.vdot(target, data)
        samples = []
        for word in product(range(4), repeat=r):
            u = pauli_matrix(word)
            samples.append((shift @ u @ shift.T) @ data @ u.conj().T / amplitude)
        np.testing.assert_allclose(np.mean(samples, axis=0), target, atol=1e-13)
        variance = np.mean([np.linalg.norm(x-target)**2 for x in samples])
        assert variance == pytest.approx(abs(amplitude)**-2 - 1)


def anticommutes(a, b):
    return sum(bool(x and y and x != y) for x, y in zip(a, b)) % 2


def stabilizer_data():
    # The [[5,1,3]] code. Pauli labels multiply by xor, ignoring phases.
    generators = [tuple("IXYZ".index(x) for x in word)
                  for word in ("XZZXI", "IXZZX", "XIXZZ", "ZXIXZ")]
    group = {(0,)*5}
    for gen in generators:
        group |= {tuple(a ^ b for a, b in zip(w, gen)) for w in group}
    centralizer = {p for p in product(range(4), repeat=5)
                   if not any(anticommutes(p, g) for g in generators)}
    return generators, group, centralizer


def support(p):
    return tuple(j for j, x in enumerate(p) if x)


def test_surviving_labels_on_each_fixed_support():
    _, group, centralizer = stabilizer_data()
    assert len(group) == 16 and group <= centralizer and len(centralizer) == 64
    d = min(len(support(p)) for p in centralizer - group)
    assert d == 3
    surviving = Counter(map(support, centralizer - group))
    for weight in range(6):
        for s in combinations(range(5), weight):
            prob = Fraction(surviving[s], 3**weight)
            assert prob <= (Fraction(2, 3)**(d-1) if weight >= d else 0)
            if weight >= d:
                for w in combinations(s, d-1):
                    fibers = Counter(tuple(p[i] for i in s if i not in w)
                                     for p in centralizer if support(p) == s)
                    assert max(fibers.values(), default=0) <= 2**(d-1)


def test_projected_dense_rotation_and_sign_cancellation():
    generators, group, centralizer = stabilizer_data()
    projector = np.eye(32, dtype=complex)
    for g in generators:
        projector = projector @ ((np.eye(32) + pauli_matrix(g))/2)
    values, basis = np.linalg.eigh(projector)
    v = basis[:, values > .5]
    assert v.shape == (32, 2)
    # This near-identity unitary has all 4^5 Pauli coefficients nonzero.
    angle = .015
    one = cos(angle)*I + 1j*sin(angle)*(X + Y + Z)/sqrt(3)
    a = tensor([one]*5)
    eta = np.linalg.norm(a - np.eye(32), ord=2)
    assert eta < .1
    expansion = {}
    for p in product(range(4), repeat=5):
        op = pauli_matrix(p)
        coeff = np.vdot(op, a) / 32
        assert abs(coeff) > 1e-15
        image = v.conj().T @ op @ v
        traceless = image - np.trace(image)*I/2
        assert np.linalg.norm(traceless)**2/2 == pytest.approx(
            float(p in centralizer - group), abs=1e-13)
        if p in centralizer - group:
            expansion[p] = (coeff, traceless)
    # Average over all sign choices from Pauli conjugation. In particular
    # two different physical errors can become the same logical operator.
    residuals = []
    for u in product(range(4), repeat=5):
        residual = sum((-1)**anticommutes(p, u) * c * op
                       for p, (c, op) in expansion.items())
        residuals.append(np.linalg.norm(residual)**2/2)
    assert np.mean(residuals) == pytest.approx(
        sum(abs(c)**2 for c, _ in expansion.values()), rel=1e-11, abs=1e-22)
    # Independent local Clifford letter permutations average uniformly
    # on each fixed support. Here each letter already has equal magnitude.
    assert np.mean(residuals) <= (2/3)**2 * eta**2
    projected = v.conj().T @ a @ v
    assert abs(np.trace(projected)/2) >= 1 - eta
    assert np.linalg.norm(projected-np.trace(projected)*I/2)**2/2 == (
        pytest.approx(residuals[0], rel=1e-8, abs=1e-20))


@pytest.mark.parametrize("q,width", [(2, 5), (3, 11), (4, 8), (5, 19), (8, 17)])
def test_interleaver_equivariance_and_erasure_spread(q, width):
    perm = {(x, j): ((x+j) % q, j) for x in range(q) for j in range(width)}
    assert len(set(perm.values())) == q * width
    for (x, j), (y, k) in perm.items():
        for s in range(q):
            assert perm[((x+s) % q, j)] == ((y+s) % q, k)
    for count in range(q+1):
        for heavy in combinations(range(q), count):
            for x in range(q):
                touched = sum(perm[x, j][0] in heavy for j in range(width))
                assert touched <= ((width+q-1)//q)*count
