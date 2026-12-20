"""Precision and multiplicity relaxations of the signed endpoint reduction."""

from itertools import permutations
from math import factorial, sqrt

import numpy as np
import pytest

from test_hecke_crystal import _rsk, hb


def check_close(a, b):
    np.testing.assert_allclose(a, b, atol=2e-13, rtol=0.)


def test_phased_columns_with_large_coherent_error():
    # A rank-one reflection at dimension 256 has error 2 on a unit vector,
    # and 1/8 on every computational column. Include a nontrivial display.
    rng = np.random.default_rng(19)
    d = 256
    perm = rng.permutation(d)
    update = np.eye(d)[:, perm]
    motion = np.linalg.qr(rng.normal(size=(d, d)))[0]
    display = motion @ update @ motion.T
    phase = np.exp(2j*np.pi*rng.uniform(size=d))
    relative = np.eye(d)-np.full((d, d), 2/d)
    physical = (motion @ relative)*phase
    error = physical-motion*phase
    check_close(np.linalg.norm(error, axis=0), 1/8)
    check_close(np.linalg.norm(error @ phase.conj()/sqrt(d)), 2.)
    trial = physical.conj().T @ display @ physical
    target = phase.conj()[:, None]*update*phase
    # In this example the reflection commutes with every relabeling.
    check_close(trial, target)
    # A second reflection with nonconstant signs no longer commutes.
    v = rng.choice([-1., 1.], size=d)/sqrt(d)
    physical = (motion @ (np.eye(d)-2*np.outer(v, v)))*phase
    trial = physical.conj().T @ display @ physical
    assert .01 < np.linalg.norm(trial-target, axis=0).max() <= .25+1e-13
    assert np.linalg.norm(trial-target, axis=1).max() <= .25+1e-13
    assert (abs(trial[perm, np.arange(d)])**2).min() >= 15/16


@pytest.mark.parametrize("copies", [1, 3, 5])
def test_clean_amplified_xor(copies):
    # Model both retained source values with unknown phases and coherent errors.
    # Check the complete operator on clean ancillas and arbitrary XOR targets.
    flip = np.array([[0., 1.], [1., 0.]])
    eye = np.eye(2)
    trials = np.array([[sqrt(1-.1**2), -.1j], [-.1j, sqrt(1-.1**2)]]) @ flip
    trials = trials @ np.diag(np.exp(1j*np.array([.3, 2.7])))
    for source in range(2):
        prep = np.array([[1.]])
        for _ in range(copies):
            prep = np.kron(prep, trials @ (flip if source else eye))
        maj = [flip if 2*i.bit_count() > copies else eye for i in range(2**copies)]
        changed = np.vstack([a*gate for a, gate in zip(prep[:, 0], maj, strict=True)])
        actual = np.kron(prep.conj().T, eye) @ changed
        ideal = np.zeros_like(actual)
        ideal[:2] = eye if source else flip
        assert np.linalg.norm(actual-ideal, 2) < 2*2**(-copies/2)


@pytest.mark.parametrize("n", [3, 4, 5])
def test_second_index_freedom(n):
    d = factorial(n)
    f = hb.fourier(n, 0.)
    labels = [(s, p, q) for s in hb.shapes(n)
              for p in hb.tableaux(s) for q in hb.tableaux(s)]
    crystal = np.zeros_like(f)
    for j, g in enumerate(permutations(range(n))):
        p, q = _rsk(g)
        s = tuple(p.count(i+1) for i in range(max(p)))
        crystal[labels.index((s, p, q)), j] = (-1)**(sum(p)-n)
    rng = np.random.default_rng(42)
    copy = np.zeros((d, d), dtype=complex)
    start = 0
    for s in hb.shapes(n):
        m = len(hb.tableaux(s))
        unitary = np.linalg.qr(rng.normal(size=(m, m))+1j*rng.normal(size=(m, m)))[0]
        copy[start:start+m*m, start:start+m*m] = np.kron(np.eye(m), unitary)
        start += m*m
    transport = f.T @ crystal
    opaque = f.T @ copy @ crystal
    assert np.linalg.norm(transport-opaque, 2) > 1.
    check_close(crystal @ opaque.conj().T, copy.conj().T @ f)
    locations = np.array([g.index(0) for g in permutations(range(n))])
    stays = locations[:, None] == locations
    assert np.max(np.sum(stays * abs(opaque)**2, axis=0)) <= .5+1e-13
    for i in range(n-1):
        left = hb.regular(n, i, 0., True)[0]
        action = transport.T @ left @ transport
        if i == 0:
            check_close(abs(action), np.eye(d))
        check_close(left @ opaque, opaque @ action)
        check_close(opaque.conj().T @ left @ opaque, action)
