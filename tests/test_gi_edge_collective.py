"""Spectral mask-sum checks. A diagonal lift is not a tensor power of X."""

from itertools import product
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from gi_antichain_signal import _algebra
from gi_phase_readout import instance


def _odd_filter(m, kind):
    group, secrets, _, _ = instance(m, 1)
    x = np.zeros(len(group))
    if kind == 'class':
        x[secrets] = 1/len(secrets)
    elif kind == 'sign':
        x = _algebra(m)[3].copy()
        x[np.abs(x) < 1e-12] = 0
    else:
        # Hermitian (both terms are involutions), odd, and not central;
        # a common mean b for all secrets would be WRONG here.
        x[secrets[0]], x[secrets[1]] = 2/3, -1/3
    return x, secrets


@pytest.mark.parametrize('m', [2, 3])
@pytest.mark.parametrize('kind', ['class', 'sign', 'noncentral'])
def test_overlapping_nested_and_disjoint_ordered_moments(m, kind):
    _, _, mult, _, traces, _, _ = _algebra(m)
    x, secrets = _odd_filter(m, kind)
    hidden_means = np.r_[0, x[secrets]]
    w = x @ x
    # These local traces were computed from the actual one-copy density
    # matrices for the null and every fixed secret. Contract the three
    # register words separately (noncommutatively on overlapping positions).
    masks = [0b001, 0b010, 0b011, 0b101, 0b110, 0b111]
    first = sum(traces**int(j).bit_count() @ x for j in masks)
    second = np.zeros(len(traces))
    for j, k in product(masks, repeat=2):
        word = np.ones((len(traces), len(x), len(x)))
        for pos in range(3):
            has_j, has_k = j & (1 << pos), k & (1 << pos)
            if has_j and has_k:
                word *= traces[:, mult]
            elif has_j:
                word *= traces[:, :, None]
            elif has_k:
                word *= traces[:, None, :]
        raw = np.einsum('sij,i,j->s', word, x, x)
        np.testing.assert_allclose(raw, w if j == k else hidden_means**2, atol=1e-13)
        second += raw
    np.testing.assert_allclose(first, len(masks)*hidden_means, atol=1e-13)
    np.testing.assert_allclose(second - first**2, len(masks)*(w-hidden_means**2), atol=1e-13)
    if kind == 'noncentral':
        assert np.ptp(hidden_means[1:]) > 0.5
    # Central-filter ratio, or its uniform-secret average for the noncentral control.
    ratio = hidden_means[1:].mean()**2 / w
    assert ratio <= 1/len(secrets) + 1e-13
    if kind == 'class':
        assert ratio == pytest.approx(1/len(secrets))


def test_all_mask_observable_equals_literal_mixture_minus_identity():
    # Build all seven linear lifts at once, without assuming the density-
    # mixture formula. Every physical operator here is sparse (dimension 512).
    _, right, _, _, _, tau, hidden = _algebra(2)
    x, _ = _odd_filter(2, 'class')
    d, t = len(tau), 3
    unit = sparse.eye(d, format='csr')
    def kron(xs):
        out = sparse.csr_matrix([[1.]])
        for a in xs:
            out = sparse.kron(out, a, format='csr')
        return out
    reference = sum(kron([sparse.csr_matrix(d * rho)] * t) for rho in hidden)/len(hidden)
    summed = sparse.eye(d**t, format='csr')
    for j in range(1, 2**t):
        for h in np.flatnonzero(x):
            shift = sparse.csr_matrix((np.ones(d), (right[h], np.arange(d))), shape=(d, d))
            summed += x[h] * kron([shift if j & (1 << pos) else unit for pos in range(t)])
    assert sparse.linalg.norm(summed-reference) < 1e-12


def test_literal_spectral_decision_past_the_chebyshev_threshold():
    # For S_2 the two physical swap matrices commute, so their *joint*
    # one-copy eigenprojectors suffice to evaluate every t=8 eigenvalue.
    # No high-dimensional quantum state and no theoretical tail bound as input.
    _, secrets, _, _ = instance(2, 1)
    _, right, _, _, _, tau, hidden = _algebra(2)
    d, t, n = len(tau), 8, len(secrets)
    unit = np.eye(d)
    shifts = [unit[:, right[h]] for h in secrets]
    np.testing.assert_allclose(shifts[0]@shifts[1], shifts[1]@shifts[0])
    signs = np.array(list(product((-1, 1), repeat=n)))
    projectors = [(unit + a*shifts[0])@(unit + b*shifts[1])/4 for a, b in signs]
    local = np.array([[np.trace(p@rho) for p in projectors] for rho in (tau, *hidden)])
    labels = np.indices((len(signs),)*t).reshape(t, -1)
    # Explicit summation of the signed value for each of the 255 masks.
    all_signs = signs[labels]
    eigenvalues = np.zeros(labels.shape[1])
    for j in range(1, 2**t):
        chosen = [i for i in range(t) if j & (1 << i)]
        eigenvalues += np.prod(all_signs[chosen], axis=0).mean(axis=1)
    r = 2**t - 1
    accepted = eigenvalues >= r/(2*n)
    probs = np.array([weights[labels].prod(axis=0)[accepted].sum() for weights in local])
    np.testing.assert_allclose(probs, [1-(1-2**-t)**n, 1, 1], atol=1e-14)
    assert r >= 64*n and max(probs[0], 1 - min(probs[1:])) <= 1/16
