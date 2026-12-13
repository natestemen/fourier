"""Literal dense checks of the bank cut; no partial transpose is a quantum gate."""

from itertools import permutations
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from gi_phase_readout import instance  # noqa: E402


X = np.array([[0., 1.], [1., 0.]])
minus = (np.eye(2)-X)/2


def active(m, secret):
    # Underlying instance() constructs literal (a,b,c) right multiplication.
    group, _, raw_tau, hidden = instance(m, 1)
    perms = list(permutations(range(m)))
    n = len(perms)
    new_order = []
    for c in range(2):
        for a in perms:
            for b in perms:
                new_order.append(group.index((b, a, c) if c else (a, b, c)))
    return (hidden[secret][np.ix_(new_order, new_order)], raw_tau, perms,
            n, perms[secret])


def gamma(mat, n, t=1):
    dims = (2, n, n)*t
    sides = len(dims)
    axes = list(range(2*sides))
    for j in range(2, sides, 3):
        axes[j], axes[j+sides] = axes[j+sides], axes[j]
    return mat.reshape(dims+dims).transpose(axes).reshape(mat.shape)


def phi(perms, s):
    n = len(perms)
    v = np.zeros(n*n)
    for a in perms:
        prod = tuple(a[i] for i in s)
        v[n*perms.index(a)+perms.index(prod)] = 1/np.sqrt(n)
    return v


@pytest.mark.parametrize("m,secret", [(1, 0), (2, 0), (2, 1)]
                         + [(3, i) for i in range(6)])
def test_rank_one_helper_and_impossible_negativity(m, secret):
    rho, tau, perms, n, s = active(m, secret)
    delta = gamma(rho-tau, n)
    v = phi(perms, s)
    assert np.allclose(delta, np.kron(X, np.outer(v, v))/(2*n))
    assert sum(abs(np.linalg.eigvalsh(delta))) == pytest.approx(1/n)
    assert np.linalg.eigvalsh(gamma(rho, n))[0] == pytest.approx((1-n)/(2*n*n))
    # The unrestricted known-matching effect witnesses the obstruction.
    e = n*n*rho
    assert np.trace(e @ (rho-tau)) == pytest.approx(.5)
    assert max(abs(np.linalg.eigvalsh(gamma(2*e-np.eye(len(e)), n)))) == pytest.approx(n)


@pytest.mark.parametrize("m,secret", [(2, 0), (2, 1), (3, 3), (3, 4)])
def test_literal_local_measurement_and_coupon_law(m, secret):
    rho, tau, perms, n, _ = active(m, secret)
    joint = []
    for r in perms:
        bank_pairs = np.diag(n*phi(perms, r)**2)
        minus_r = np.kron(minus, bank_pairs)
        marginal = np.kron(np.eye(2), bank_pairs)
        joint.append(np.trace(minus_r @ rho))
        assert np.trace(minus_r @ tau) == pytest.approx(1/(2*n))
        assert np.trace(marginal @ rho) == pytest.approx(1/n)
    assert joint == pytest.approx([0 if j == secret else 1/(2*n) for j in range(n)])


@pytest.mark.parametrize("secret", [0, 1])
def test_two_copy_ppt_bound_and_known_label_gap(secret):
    rho, tau, perms, n, s = active(2, secret)
    diff = np.kron(rho, rho)-np.kron(tau, tau)
    bound = (1 + 1/n)**2 - 1
    assert 0 < sum(abs(np.linalg.eigvalsh(gamma(diff, n, t=2)))) <= bound+1e-12
    e1 = np.eye(len(rho))-np.kron(minus, np.diag(n*phi(perms,s)**2))
    e = np.kron(e1, e1)
    ppt = np.linalg.eigvalsh(gamma(e, n, t=2))
    assert min(ppt) >= -1e-12 and max(ppt) <= 1+1e-12
    assert np.trace(e @ diff) == pytest.approx(1-(1-1/(2*n))**2)
    assert 0 < np.trace(e @ diff) <= bound/2
