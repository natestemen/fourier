"""Mixed-spin couplings on signed words and the full support of shifted lengths."""

from collections import Counter
from fractions import Fraction
from itertools import product
from math import factorial, prod

import numpy as np
import pytest

from experiments.hook_recursion import forward, inverse, seed
from experiments.mixed_spin import (
    double_staircase, intertwiner, mixed_source, ordinary_dimension, pad_shifted,
    pad_spin, shifted_content, shifted_dimension, shifted_ops, shifted_words,
    spin_generators,
)
from experiments.spin_phase import blade, gamma, spin_bell
from experiments.streaming_induction import tableau_contents, tableaux, young_generator
from fourier.diagrams import partitions


def close(a, b):
    np.testing.assert_allclose(a, b, atol=2e-11, rtol=0)


def cycle_edges(cycle_type):
    """A product of distinct adjacent generators for the cycle class."""
    start = 0
    for size in cycle_type:
        yield from range(start, start+size-1)
        start += size


def ordinary_character(shape, mu):
    edges = list(cycle_edges(mu))
    # No nonempty subset of these swaps returns the tableau.
    return sum(Fraction(1, prod(c[i+1]-c[i] for i in edges))
               for c in map(tableau_contents, tableaux(shape)))


def mixed_character(sigma, mu):
    """Trace of A times V_sigma, pairing consecutive diagonal Clifford factors."""
    if any(x % 2 == 0 for x in mu):
        return 0
    starts = list(cycle_edges(mu))[::2]
    trace = Fraction()
    for path in shifted_words(sigma):
        q = [x*(x+1)//2 for x in (shifted_content(path, i) for i in range(len(path)))]
        trace += prod(Fraction(q[i+1], 2*(q[i+1]-q[i])*(q[i+2]-q[i+1]))
                      for i in starts)
    return (1 << sum(sigma))*trace


@pytest.mark.parametrize("sigma", [(2,), (4,), (3, 1), (4, 2), (3, 2, 1)])
def test_character_formula_against_literal_shifted_generators(sigma):
    n = sum(sigma)
    explicit, shifted = spin_generators(n), shifted_ops(sigma)
    for mu in partitions(n):
        a, b = np.eye(len(explicit[0])), np.eye(len(shifted[0]))
        for i in cycle_edges(mu):
            a = a @ explicit[i]
            b = b @ shifted[i]
        close(a.trace()*b.trace(), float(mixed_character(sigma, mu)))


@pytest.mark.parametrize("n", [2, 4, 6, 8, 10])
def test_exact_interval_of_shifted_lengths(n):
    parts = [tuple(lam) for lam in partitions(n)]
    strict = [lam for lam in parts if len(lam) == len(set(lam))]
    odd = [mu for mu in parts if all(x % 2 for x in mu)]
    chars = {lam: {mu: ordinary_character(lam, mu) for mu in odd} for lam in parts}
    sizes = {mu: prod(j**a*factorial(a) for j, a in Counter(mu).items()) for mu in odd}
    lengths = {lam: set() for lam in parts}
    incident = {sigma: set() for sigma in strict}
    for sigma in strict:
        weights = {mu: mixed_character(sigma, mu)/sizes[mu] for mu in odd}
        total = 0
        for lam in parts:
            mult = sum(chars[lam][mu]*weights[mu] for mu in odd)
            assert mult.denominator == 1 and mult >= 0
            if mult:
                lengths[lam].add(len(sigma))
                incident[sigma].add(lam)
            total += mult*ordinary_dimension(lam)
        assert total == (1 << n)*shifted_dimension(sigma)
    for lam in parts:
        d = sum(i < row for i, row in enumerate(lam))
        s = min(i+row for i, row in enumerate(lam+(0,)))
        assert lengths[lam] == set(range(d, s+1))
    for p in range(1, max(map(len, strict))+1):
        reached = {(n,)}
        for t in range(1, 5):
            reached = set().union(*(edges for sigma, edges in incident.items()
                                    if len(sigma) <= p and reached & edges))
            cap = min(p, 1 << (t-1))
            assert reached == {lam for lam in parts if len(lam) <= cap or lam[cap] <= cap}


def mask_and_sign(y, negative):
    mask = sum(1 << i for i, a in enumerate(y) if a in negative)
    inversions = sum(a > b and a in negative and b in negative
                     for i, a in enumerate(y) for b in y[i+1:])
    return mask, (-1)**inversions


def test_negative_letters_absorbed_by_a_single_spin():
    n = 4
    axes = gamma(n)
    generators = spin_generators(n)
    for neg in ({1}, {0, 2}, {0, 1, 2}):
        for y in product(range(3), repeat=n):
            mask, sign = mask_and_sign(y, neg)
            g = sign*blade(axes, mask)
            for i, op in enumerate(generators):
                v = y[:i]+y[i:i+2][::-1]+y[i+2:]
                mask2, sign2 = mask_and_sign(v, neg)
                h = sign2*blade(axes, mask2)
                eta = -1 if y[i] == y[i+1] and y[i] in neg else 1
                close(eta*h @ op, op @ g)


@pytest.mark.parametrize("lam,a,b", [((2,), 1, 1), ((1, 1), 1, 1), ((2, 1, 1), 1, 1)])
def test_forward_coupling_from_fat_hook(lam, a, b):
    n = sum(lam)
    p, q = a+b, n
    r = (q,)*p
    m = p*q
    beta = double_staircase(p, q)
    bridge = intertwiner(mixed_source(r), shifted_ops(beta), seed=7)
    runs, chain, _, _ = seed(lam, a, b)
    axes = gamma(n)
    d = 1 << (n//2)
    e = 1 << (m//2)
    size = len(tableaux(lam))*d
    words = {}
    for j, tab in enumerate(tableaux(lam)):
        for y, amp in inverse(runs, chain, tab).items():
            mask, sign = mask_and_sign(y, set(range(a, p)))
            for (copy, word), coeff in forward(y, (1,)*p).items():
                tabs = tableaux(copy[-1])
                block = words.setdefault(copy, np.zeros((len(tabs)*d, size), complex))
                i = tabs.index(word)
                block[i*d:(i+1)*d, j*d:(j+1)*d] += amp*coeff*sign*blade(axes, mask).conj()
    gram = np.zeros((size, size), complex)
    for copy, block in words.items():
        gram += block.conj().T @ block
        for old, new in zip(mixed_source(lam), mixed_source(copy[-1])):
            close(block @ old, new @ block)
        suffix = tuple(i+1 for i in range(p)
                       for _ in range(q-(copy[-1][i] if i < len(copy[-1]) else 0)))
        indices = [tableaux(r).index(tab+suffix) for tab in tableaux(copy[-1])]
        padded = bridge.reshape(len(bridge), -1, e)[:, indices, :] @ pad_spin(n, m)
        out = padded.reshape(len(bridge), -1) @ block
        for old, new in zip(mixed_source(lam), shifted_ops(beta)):
            close(out @ old, new @ out)
    close(gram, np.eye(size))


def rectangle_mask_blocks(p, q):
    """Signed word transform from [R] x exterior, indexed by output copy chains."""
    r = (q,)*p
    n = sum(r)
    runs, chain, _, _ = seed(r, p, 0)
    blocks = {}
    for j, tab in enumerate(tableaux(r)):
        for y, amp in inverse(runs, chain, tab).items():
            for mask in range(1 << n):
                z = tuple((mask >> i) & 1 for i in range(n))
                yz = tuple(a+p*b for a, b in zip(y, z))
                _, sign = mask_and_sign(yz, set(range(p, 2*p)))
                for (copy, word), coeff in forward(yz, (1,)*p+(-1,)*p).items():
                    basis = tableaux(copy[-1])
                    block = blocks.setdefault(copy, np.zeros((len(basis), len(tableaux(r)) << n)))
                    block[basis.index(word), (j << n)+mask] += sign*amp*coeff
    return blocks


@pytest.mark.parametrize("small,p,q", [((2,), 2, 2), ((3, 1), 2, 2), ((4,), 1, 4)])
def test_reverse_coupling_with_arbitrary_rectangular_gauge(small, p, q):
    m = p*q
    n = sum(small)
    r = (q,)*p
    beta = double_staircase(p, q)
    d = 1 << (m//2)
    bridge = intertwiner(mixed_source(r), shifted_ops(beta), seed=13)
    right = (bridge.conj().T @ pad_shifted(small, beta)).reshape(-1, d, len(shifted_ops(small)[0]))
    bell = spin_bell(m).conj().T.reshape(d*d, d, d)
    incoming = np.einsum("txy,xu,pyv->ptuv", bell, pad_spin(n, m), right)
    incoming = incoming.reshape(len(tableaux(r))*d*d, -1)
    sources = [np.kron(a, b) for a, b in zip(spin_generators(n), shifted_ops(small))]
    gram = np.zeros((incoming.shape[1], incoming.shape[1]), complex)
    for copy, block in rectangle_mask_blocks(p, q).items():
        coupled = block @ incoming
        gram += coupled.conj().T @ coupled
        for i, source in enumerate(sources):
            close(coupled @ source, young_generator(copy[-1], i+1) @ coupled)
    close(gram, np.eye(len(gram)))
