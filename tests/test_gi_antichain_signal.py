"""Actual joint-mask interference vs equal-mask and incoherent baselines."""

from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from gi_antichain_signal import _algebra, contraction_probabilities, dense_probabilities


def expected(m, count):
    # Independent character degrees of S_1, S_2, and S_3.
    dims = {1: (1,), 2: (1,1), 3: (1,1,2)}[m]
    n = sum(d*d for d in dims)
    null = sum(d**4 for d in dims)/(count*n*n)
    b_h = sum(d**3 for d in dims)/(n*n)
    return np.array([null]+[null+(1-1/count)*b_h**2]*n)


@pytest.mark.parametrize("t,masks", [
    (1, (1,)), (2, (1,2)), (3, (3,5,6)), (3, (1,6)), (3, (1,3,7)),
])
def test_full_wreath_tensor_measurement(t, masks):
    brute = dense_probabilities(2,t,masks)
    assert brute == pytest.approx(expected(2,len(masks)))
    assert contraction_probabilities(2,t,masks) == pytest.approx(brute)


@pytest.mark.parametrize("t,masks", [
    (1, (1,)), (3, (3,5,6)), (3,(1,6)), (3,tuple(range(1,8))),
    (4,(3,5,6,9,10,12)),
    (5, tuple(sum(1<<i for i in pair) for pair in combinations(range(5),2))),
])
def test_nonabelian_coefficient_contraction(t, masks):
    # All 6 s, including two non-self-inverse s. The operator products in
    # overlapping positions are formed with the nonabelian group law.
    probs = contraction_probabilities(3,t,masks)
    assert probs == pytest.approx(expected(3,len(masks)))
    if len(masks) > 1:
        assert min(probs[1:])-probs[0] > 0


def test_randomizing_mask_destroys_this_signal():
    masks = (3,5,6)
    mixed = np.mean([contraction_probabilities(3,3,[j]) for j in masks], axis=0)
    assert max(abs(mixed[1:]-mixed[0])) < 1e-12
    coherent = contraction_probabilities(3,3,masks)
    assert coherent[1]-coherent[0] == pytest.approx(25/486)


@pytest.mark.parametrize("masks", [(), (0,), (3,3), (8,), (True,)])
def test_mask_guards(masks):
    with pytest.raises(ValueError):
        contraction_probabilities(2,3,masks)


def test_dense_guard_before_allocation():
    with pytest.raises(ValueError):
        dense_probabilities(3,2,(1,2))


def test_mask_density_for_distinct_complex_noncentral_filters():
    # Use all three masks on two input copies and an unrelated contraction
    # on each branch. Compute the mask Gram matrix from physical blocks.
    e, right, _, _, _, tau, hidden = _algebra(2)
    d = len(tau)
    one = np.eye(d)
    regs = [one[:, rows] for rows in right]
    rng = np.random.default_rng(192)
    weights = np.array([1, 1j, -2], dtype=complex)/np.sqrt(6)
    base, joint = [], []
    for mask in (1, 2, 3):
        coeff = rng.normal(size=d)+1j*rng.normal(size=d)
        coeff /= np.abs(coeff).sum()
        base.append(sum(c*r for c,r in zip(coeff,regs)))
        joint.append(sum(c*np.kron(r if mask&1 else one, r if mask&2 else one)
                         for c,r in zip(coeff,regs)))
    assert e == 0
    for rho in (tau,*hidden):
        two = np.kron(rho,rho)
        raw = np.array([[a*b.conjugate()*np.trace(left@two@right_op.conj().T)
                         for b,right_op in zip(weights,joint)] for a,left in zip(weights,joint)])
        mu = np.array([np.trace(b@rho) for b in base])
        eta = np.array([np.trace(b.conj().T@b@rho) for b in base])
        v = weights*mu
        predicted = np.outer(v,v.conj()) + np.diag(np.abs(weights)**2*(eta-np.abs(mu)**2))
        assert np.allclose(raw,predicted)


def test_coherently_retained_flags_including_failure():
    # Isometry with two different Kraus operators per mask, each a coherent
    # linear combination of right translations. Keep all flag coherences.
    from itertools import product
    _, right, _, _, _, tau, hidden = _algebra(2)
    d = len(tau)
    one = np.eye(d)
    regs = [one[:, rows] for rows in right]
    weights = np.array([1, 1j, -2])/np.sqrt(6)
    base, lifted = [], []
    for mask in (1,2,3):
        r, q = regs[mask], regs[mask+2]
        def lift(v):
            return np.kron(v if mask&1 else one, v if mask&2 else one)
        for sign in (1,-1):
            base.append((r+sign*1j*q)/2)
            lifted.append((lift(r)+sign*1j*lift(q))/2)
    for rho in (tau,*hidden):
        two = np.kron(rho,rho)
        v = np.array([weights[j//2]*np.trace(b@rho) for j,b in enumerate(base)])
        actual = np.zeros((6,6),complex)
        for i,j in product(range(6),repeat=2):
            alpha = weights[i//2]*weights[j//2].conjugate()
            actual[i,j] = alpha*np.trace(lifted[i]@two@lifted[j].conj().T)
            pred = (alpha*np.trace(base[i]@rho@base[j].conj().T)
                    if i//2 == j//2 else v[i]*v[j].conjugate())
            assert actual[i,j] == pytest.approx(pred)
        assert np.trace(actual) == pytest.approx(1.)
