"""Checks for the balanced cut commutator and its multiplicity sectors."""
from itertools import permutations
from math import factorial, sqrt

import numpy as np
import pytest

from experiments import ferrers_hits as fh
from experiments import ferrers_norm as fn


def test_active_moments():
    for length in range(1, 100):
        a = np.arange(length+1)
        source, target, scale = fn.active_lines(length)
        assert scale**2 == pytest.approx(length*(length+3)/6)
        assert a @ source**2 == pytest.approx(length/3)
        assert a @ target**2 == pytest.approx((2*length+3)/5)


@pytest.mark.parametrize("m,length", [(1, 1), (2, 2), (3, 1), (3, 3)])
def test_signed_hit_transfer(m, length):
    sh, p, s = fn.hybrid_line(m, length)
    th, q, t = fn.hybrid_line(m, length, True)
    js, jt = (fh.visible(shape, column=True) for shape in (sh, th))
    for line, embedding in ((s, js), (t, jt)):
        assert np.linalg.norm(line) == pytest.approx(1)
        np.testing.assert_allclose(embedding @ (embedding.T @ line), line, atol=2e-13)
    display = fn.tableau_transfer(m, range(1, 2*m+1, 2))
    word = jt @ fn.tableau_transfer(m, range(m)) @ js.T
    mu = fh.transpose((m+1, m-1))
    scale = sqrt(fh.hook_dimension(sh)*fh.hook_dimension(th))
    scale /= (2*m+1)*fh.hook_dimension(mu)
    block = (q @ display @ p)*scale*word
    amp = sqrt(2*length*(length+3))/6
    np.testing.assert_allclose(block @ s, amp*t, atol=2e-13)
    np.testing.assert_allclose(block.T @ t, amp*s, atol=2e-13)
    counts = [np.array([w[:m].count(0) for w in fh.words(fh.transpose(shape))])
              for shape in (sh, th)]
    comm = (counts[1][:, None] - counts[0][None, :])*block
    assert t @ comm @ s == pytest.approx(amp*(length+9)/15)


@pytest.mark.parametrize("m", [1, 2])
def test_phase_on_physical_permutations(m):
    n = 2*m+1
    y = fh.hybrid_code(n)
    h = fh.hit_counts(n, range(1, n, 2), range(m))
    rec = fh.hybrid_records(n)
    a = np.array([w[:m].count(0) for _, _, w in rec])
    vectors = []
    for target in (False, True):
        shape, display, word = fn.hybrid_line(m, m, target)
        vector = np.zeros(len(rec))
        vector[[sh == shape for sh, _, _ in rec]] = np.kron(display, word)
        vectors.append(vector)
    s, t = vectors
    st = (y.T @ (a*t))*(y.T @ s) - (y.T @ t)*(y.T @ (a*s))
    assert st @ h == pytest.approx(sqrt(2*m*(m+3))*(m+9)/90)
    assert abs(st @ np.exp(1j*np.pi*h/(6*m))) > m/210
    parity = y @ ((-1.)**h / sqrt(len(h)))
    outside = np.array([n-sh[0] for sh, _, _ in rec])
    assert (m+1-outside)**2 @ parity**2 == pytest.approx((m+1)**2/n)
    assert sum(p**2 for p, (sh, _, _) in zip(parity, rec) if len(sh) > 2) < 1e-24


def test_multiplicities():
    for m in range(1, 30):
        for spin in (1, 3, 5):
            total = sum(fn.copies(m, a)*fn.copies(m+1, b)
                        for a in range(m+1) for b in range(m+2)
                        if abs(a-b) <= spin <= a+b)
            assert total == fn.copies(2*m+1, spin)


@pytest.mark.parametrize("m", [1, 2])
def test_signed_subset_frame(m):
    n = 2*m+1
    basis = fh.words((m, m+1))
    subset = np.zeros((factorial(n), len(basis)))
    for i, g in enumerate(permutations(range(n))):
        word = tuple(1-v % 2 for v in g)
        subset[i, basis.index(word)] = fh.sign(g)/sqrt(factorial(m)*factorial(m+1))
    np.testing.assert_allclose(fn.subset_sector(m), fh.hybrid_code(n) @ subset, atol=2e-13)
