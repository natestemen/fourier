"""Group the terminal Clifford directions, then close the residual by two reflections."""
from fractions import Fraction
from math import comb, sqrt

import numpy as np
import pytest

from experiments.corner_swap import corner_bands, cut_ranks, normalized_work, sweep, transfer
from experiments.rectangle_spin import volume
from experiments.spin_phase import gamma, frame_gram
from experiments.square_frame import sparse_frame
from experiments.square_spin import corner_law, register_swap


def close(a, b):
    np.testing.assert_allclose(a, b, atol=2e-11, rtol=0)


@pytest.mark.parametrize("p", [2, 4, 6, 8, 14, 24, 32, 64])
def test_corner_mass_and_dual_normalization(p):
    def central(j):
        return Fraction(comb(2*j, j), 4**j)

    prob = corner_law(p)
    for i, value in enumerate(prob):
        w = (4*i+1)*central(i)**2
        assert value*p*p == w*(p-i)*central(p-i)/central(p+i)
    b, bands = corner_bands(p)
    assert sorted(i for band in bands for i in band.indices) == list(range(p))
    for band in bands:
        x = band.indices
        r = np.array(prob, float)[x]/band.probability
        coeff = band.dual / (r*band.scale)[:, None]
        assert np.linalg.norm(coeff, axis=1).max() <= 1+1e-13
        close(band.scale*b[x].T @ (r[:, None]*coeff), band.rows.T)
        close(band.rows @ band.rows.T, np.eye(len(x)))
        assert band.scale >= len(x)-1e-12
    remainder, public = sweep(p, bands)
    close(remainder @ remainder.T + public @ public.T, np.eye(p))
    assert np.linalg.norm(remainder, 2) < 1
    assert normalized_work(p) >= p-1e-10


@pytest.mark.parametrize("p", [2, 4, 6, 8, 10, 16, 32, 64, 128])
def test_exact_two_reflection_completion(p):
    x, y, passes = transfer(p)
    assert passes >= 1
    close(x @ x.T, np.eye(p))
    close(y @ y.T, np.eye(p))
    close(x @ y.T, np.eye(p)/2)
    close(y[:, :p], np.zeros((p, p)))
    first = x - 2*(x @ y.T) @ y
    second = 2*(first @ x.T) @ x-first
    close(second, y)


@pytest.mark.parametrize("p", [12, 28, 40])
def test_triangular_dual_preserves_contiguous_cut_ranks(p):
    rows, _ = sparse_frame(p, 2)
    matrix = frame_gram(rows)
    dual = np.linalg.inv(np.linalg.cholesky(matrix)).T
    for a, b in zip(cut_ranks(matrix), cut_ranks(dual), strict=True):
        # The equality is exact at exact rank. Allow a singular value
        # near the numerical threshold to move on inversion.
        assert abs(a-b) <= 1


def test_physical_turn_after_frame_extraction():
    # Two hidden axes, two target axes, two sweep axes, two spare axes.
    p = 2
    rows = corner_bands(p)[1][0].rows
    x, y, passes = transfer(p)
    assert passes == 1
    k = gamma(p).conj()
    w = gamma(6)
    pk = volume(k)
    ident = np.eye(16)
    hidden = np.array([np.kron(1j*a @ pk, np.eye(8)) for a in k])
    public = np.array([np.kron(pk, a) for a in w])
    scratch = public[2:]
    exposed = np.einsum("ij,jab->iab", y[:, p:], scratch)
    take = ident
    for vec, axis in zip(rows, scratch[:p], strict=True):
        h = np.einsum("i,iab->ab", vec, hidden)
        take = (take + h @ axis @ take)/sqrt(2)
    for i, a in enumerate(hidden):
        close(take @ a @ take.conj().T, np.einsum("i,iab->ab", x[i, p:], scratch))
    # Reflection about the image follows a sign on the chosen public plane.
    recover = take @ volume(scratch) @ take.conj().T @ volume(exposed) @ take
    for a, v in zip(hidden, exposed, strict=True):
        close(recover @ a @ recover.conj().T, v)
    # These even products act on public registers alone. Compare with the
    # full operator, including its phase and with arbitrary scratch input.
    from experiments.square_spin import frequencies
    basis = frequencies(p)[2]
    frame = np.einsum("ji,jab->iab", basis, exposed)
    target = np.einsum("ji,jab->iab", basis, public[:p])
    unitary = parity = ident
    for j, (a, b) in enumerate(zip(frame, target, strict=True)):
        pair = -1j*a @ b
        angle = np.pi*(2*j+1)/4
        unitary = np.cos(angle)*unitary + 1j*np.sin(angle)*pair @ unitary
        parity = pair @ parity
    unitary = (unitary + 1j*parity @ unitary)/sqrt(2)
    close(recover.conj().T @ unitary @ recover, np.kron(register_swap(p)[1], np.eye(4)))
