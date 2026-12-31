"""Finite algebra checks for the physical-bank parity decoder."""
from itertools import combinations, permutations, product
from math import comb, factorial

import numpy as np
import pytest

from experiments.frame_resource import fourier_blocks, group_tables


def _fixed(n, size):
    return [frozenset(x) for x in combinations(range(n), size)]


def _match(n, shift):
    pairs = [(i, i+1) for i in range(shift, n-1, 2)]
    return [frozenset(x) for x in product(*pairs)]


def _kernel(n, left, right):
    """Overlap of parity keys for the identity and every permutation."""
    group = list(permutations(range(n)))
    result = []
    for g in group:
        value = 0
        for a in right:
            diff = a ^ frozenset(g[i] for i in a)
            value += sum((-1)**len(diff & b) for b in left)
        result.append(value / (len(left)*len(right)))
    return np.array(result)


def _character(n, r):
    assert r % 2 == 0
    return (-1)**(r//2) * comb(n//2, r//2)/comb(n, r)


@pytest.mark.parametrize("n", range(3, 7))
def test_independent_physical_probes(n):
    left, right = _fixed(n, n//2), _fixed(n, (n-1)//2)
    kernel = _kernel(n, left, right)
    for value, g in zip(kernel, permutations(range(n)), strict=True):
        expected = np.mean([_character(n, len(a ^ frozenset(g[i] for i in a))) for a in right])
        assert value == pytest.approx(expected)
    assert kernel[0] == 1
    assert np.max(np.abs(kernel[1:])) < 1
    assert sum(abs(kernel[1:])**(4*n.bit_length())) < 1


@pytest.mark.parametrize("n", [3, 5, 7])
def test_alternating_probe_matchings_have_the_required_decay(n):
    right = _fixed(n, n//2)
    first = _kernel(n, _match(n, 0), right)
    second = _kernel(n, _match(n, 1), right)
    # More sensitive than a row sum, check all kernels in the two frames.
    for g, v, w in zip(permutations(range(n)), first, second, strict=True):
        for shift, actual in enumerate((v, w)):
            predicted = np.mean([_character(n, len(b ^ frozenset(g[i] for i in b)))
                                 for b in _match(n, shift)])
            assert actual == pytest.approx(predicted)
    assert first[0] == second[0] == 1
    assert sum(abs(first[1:] * second[1:])**(2*n.bit_length())) < 1
    assert np.max(np.abs(first[1:] * second[1:])) < 1


def _pieces(n, mask, t):
    """XOR of a bounded number of fixed-cut masks for even mask size."""
    assert len(mask) % 2 == 0
    step = 2*min(t, n-t)
    masks = []
    for start in range(0, len(mask), step):
        subset = sorted(mask)[start:start+step]
        half = len(subset)//2
        outside = sorted(set(range(n))-set(subset))[:t-half]
        masks.extend([set(inside + outside) for inside in (subset[:half], subset[half:])])
    return masks


def _codes(n):
    cols = []
    for k in range((n-1).bit_length()):
        col = {i for i in range(n-1) if (i >> k) & 1}
        if len(col) % 2:
            col.add(n-1)
        cols.append(col)
    for i in range(n-1):
        if all((i in col) == (n-1 in col) for col in cols):
            cols.append({n-1, (i+1) % (n-1)})
            break
    out = []
    for col in cols:
        if len(col) == n//2:
            out += [set(sorted(col)[:2]), set(sorted(col)[2:])]
        else:
            out.append(col)
    return out


@pytest.mark.parametrize("n", [6, 8, 10, 12, 16, 26, 64])
def test_even_relative_walsh_columns(n):
    cols = _codes(n)
    assert all(len(col) != n//2 and len(col) % 2 == 0 for col in cols)
    assert len({tuple(i in col for col in cols) for i in range(n)}) == n
    g = np.random.default_rng(n).permutation(n)
    for col in cols:
        parts = _pieces(n, col, n//2-1)
        assert all(len(p) == n//2-1 for p in parts)
        bits = []
        for j in range(n-1):
            targets = _pieces(n, {j, n-1}, n//2)
            assert all(len(q) == n//2 for q in targets)
            bits.append(sum(len(q & {g[i] for i in p}) for p in parts for q in targets) % 2)
        image = set(np.flatnonzero(bits))
        if len(image) != len(col):
            image = set(range(n)) - image
        assert image == {g[i] for i in col}


@pytest.mark.parametrize("n", [3, 4])
def test_decoder_multiplication_leaves_one_bank_maximally_mixed(n):
    """Use tilde coordinates, so tracing out the extra physical leg is literal."""
    rng = np.random.default_rng(903)
    mul, inv = group_tables(n)
    size = factorial(n)
    right = mul[:, inv].T
    # For each x, the output at y has input x*y since y = x^{-1}h.
    assert np.array_equal(np.argsort(mul[inv, :], axis=1), mul)
    for basis in fourier_blocks(n).values():
        d = len(basis)
        vec = rng.normal(size=d) + 1j*rng.normal(size=d)
        vec /= np.linalg.norm(vec)
        h = np.einsum("i,ix->x", vec, basis[:, 0])
        result = h[mul]/np.sqrt(size)
        density = result @ result.conj().T
        predicted = np.einsum("i,j,ikx,jky->xy", vec, vec.conj(), basis, basis)/d
        np.testing.assert_allclose(density, predicted, atol=1e-13)
        for r in right:
            np.testing.assert_allclose(density[np.ix_(r, r)], density, atol=1e-13)
        averaged = np.mean([density[np.ix_(l, l)] for l in mul], axis=0)
        expected = np.einsum("ijx,ijy->xy", basis, basis)/d**2
        np.testing.assert_allclose(averaged, expected, atol=1e-13)
