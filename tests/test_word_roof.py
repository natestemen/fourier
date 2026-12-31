"""Check the reflected character construction and its use on general inputs."""
from itertools import permutations
from math import factorial, prod, sqrt

import numpy as np

from experiments.one_sided import decode
from experiments.seed_both import reference
from experiments.streaming_induction import partitions
from experiments.strip_lift import representation, tableaux
from experiments.word_roof import character_matrix, finite_two, sine_matrix


def _cycles(mu):
    g = []
    for length in mu:
        block = list(range(len(g)+1, len(g)+length+1))
        g.extend(block[1:]+block[:1])
    return tuple(g)


def test_character_coordinates_against_young_traces():
    for n in range(1, 9):
        parts = [tuple(p) for p in partitions(n)]
        expected = []
        for mu in parts:
            z = prod(j**mu.count(j)*factorial(mu.count(j)) for j in set(mu))
            expected.append([np.trace(representation(lam, _cycles(mu)))/sqrt(z)
                             for lam in parts])
        q = character_matrix(n)
        np.testing.assert_allclose(q, np.transpose(expected), atol=2e-13)
        np.testing.assert_allclose(q @ q.T, np.eye(len(q)), atol=2e-13)


def test_reflected_shifts_and_dyadic_phases():
    m = 64
    s = sine_matrix(m)
    b = np.arange(1, m)
    row, col = b[:, None], b[None, :]
    for j in range(1, m//4):
        t = (s*(2*np.cos(np.pi*j*b/m))) @ s.T
        reflect = 1.*(row+col == j)+(row+col == 2*m-j)
        np.testing.assert_allclose(t+reflect, abs(row-col) == j, atol=5e-14)
        assert np.isclose(np.diag(t)[:m//2].sum(), -(j % 2 == 0))
        low = j & -j
        sign = (-1)**((j//low-1)//2)
        phase = sign*np.exp(1j*np.pi*(row-col)/(2*low))
        np.testing.assert_allclose((t+reflect)*phase,
                                   1j*(row-col == j)-1j*(col-row == j), atol=5.e-14)


def test_three_shears_including_all_leakage():
    # Operator norm over both input partitions, including all oscillator
    # levels and all fermion occupations in the finite output space.
    errors = [finite_two(m, 16) for m in (6, 8, 10)]
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] < .20
    assert finite_two(10, 16, correct_diagonal=False) > .90


def _compose(x, y):
    return tuple(x[i] for i in y)


def test_fixed_matching_routes_low_and_high_bits():
    for level in range(1, 8):
        s = 1 << level
        full = tuple(range(2*s))

        def rotate(x):
            return (2*x % s)+(x >> (level-1))

        h = [0]*(2*s)
        for x in range(s):
            a, b = 2*x, 2*rotate(x)+1
            h[a], h[b] = b, a
        layer = tuple(i^1 for i in full)
        c = _compose(layer, h)
        assert _compose(h, h) == full
        # Conjugate each individual bit-zero switch.
        for i in range(s//2):
            switch = list(full)
            switch[4*i], switch[4*i+2] = 4*i+2, 4*i
            for j in range(level):
                a, b = [r for r in full if switch[r] != r]
                assert a % 2 == 0 and b == a ^ (2 << j)
                switch = _compose(_compose(c, switch), np.argsort(c))
        ce = tuple(2*rotate(i//2) if i % 2 == 0 else i for i in full)
        co = _compose(layer, _compose(ce, layer))
        local = tuple(i + (i % 4 == 1) - (i % 4 == 2) for i in full)
        shuffle = _compose(local, _compose(ce, co))
        assert shuffle == tuple((2*i) % (2*s)+i//s for i in full)


def test_exchange_kernel_shape_extraction_and_clean_decoder():
    n = 4
    group = tuple(permutations(range(n)))
    size = factorial(n)
    parts = [tuple(p) for p in partitions(n)]
    pos = {g:i for i, g in enumerate(group)}
    mul = np.array([[pos[_compose(x, y)] for y in group] for x in group])
    inv = [pos[tuple(np.argsort(g))] for g in group]
    fourier = reference(n)
    f = np.zeros(size, complex)
    chars = []
    offset = 0
    blocks = {}
    for lam in parts:
        d = len(tableaux(lam))
        blocks[lam] = fourier[offset:offset+d*d].reshape(d, d, size)
        offset += d*d
        chars.append(np.einsum("ppg->g", blocks[lam])/sqrt(d))
        f += d*d*chars[-1]/size**1.5
    # Construct (14) directly as convolution on two group registers.
    quot = mul[:, inv]
    exchange = f[mul[quot[:, None, :, None], quot[None, :, None, :]]]
    split = np.eye(size)[mul]/sqrt(size)
    out = np.einsum("abij,ijg->abg", exchange, split)
    recovered = {}
    for lam, chi in zip(parts, chars, strict=True):
        b = blocks[lam]
        # Formula (12) followed by extracting a shape using its character.
        data = np.einsum("abg,a->bg", out, chi)
        np.testing.assert_allclose(data, np.einsum("ijg,ijh->gh", b, b), atol=2e-13)
        # Formula (13) from controlled inverse Young action, then exchange.
        calib = np.stack([representation(lam, tuple(i+1 for i in g)).T for g in group],
                         axis=1)/sqrt(size)
        result = np.einsum("tbp,abij,ig,tj->pag", calib.conj(), exchange, data,
                           calib[:, :, 0], optimize=True)
        recovered[lam] = result
    np.testing.assert_allclose(decode(n, recovered), fourier, atol=2e-13)
