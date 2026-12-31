"""Finite checks of the one-datum, four-guard packet promise."""
from functools import cache
from itertools import combinations, permutations, product

import numpy as np
import pytest

from experiments.frame_geometric import path_phase
from test_endpoint_pair import _standard
from test_hecke_carrier import _column_path, _column_word, _shape
from test_hecke_crystal import _inverse_scan, _rsk, hb, tableaux


D = _column_path((2, 2))


def _pad(word):
    guard = _column_word(D)
    padded = []
    for i, datum in enumerate(word):
        padded.extend(len(word) + 4*i + j for j in guard)
        padded.append(datum)
    return tuple(padded)


@cache
def _phase(p, q):
    return (-1)**(sum(q)-len(q)) * path_phase(p, .37) * path_phase(q, .37)


@pytest.mark.parametrize("n", [3, 4, 5])
def test_padded_low_tableau_replacement(n):
    assert _rsk(_column_word(D)) == (D, D)
    for word in permutations(range(n)):
        low, rec = _rsk(word)
        padded = _pad(word)
        p, q = _rsk(padded)
        assert p[:n] == low
        for target in tableaux(_shape(low)):
            changed = _inverse_scan(target + p[n:], q)
            assert changed == _pad(_inverse_scan(target, rec))
            new_p, new_q = _rsk(changed)
            assert (new_p, new_q) == (target + p[n:], q)
            ratio = _phase(new_p, new_q) / _phase(p, q)
            assert ratio == pytest.approx(_phase(target, rec) / _phase(low, rec),
                                          abs=1e-12, rel=0)


def test_every_subset_of_four_packets_fits():
    rng = np.random.default_rng(461)
    guards = [_column_word(p) for p in tableaux((2, 2))]
    assert all(_rsk(g)[1] == D for g in guards)
    for chosen in product(guards, repeat=4):
        # Interleave the alphabets, allowing the datum to have any rank.
        slots = rng.permutation(20).reshape(4, 5)
        packets = []
        for (*letters, datum), guard in zip(slots, chosen, strict=True):
            alphabet = sorted(letters)
            packets.append(tuple(alphabet[i] for i in guard) + (datum,))
        for k in range(1, 5):
            for subset in combinations(packets, k):
                word = _standard(tuple(x for packet in subset for x in packet))
                shape = _shape(_rsk(word)[0])
                assert max(shape[0], len(shape)) <= 3*k


def test_physical_packet_fourier_support():
    labels = [(p, q) for a in hb.shapes(4) for p in tableaux(a) for q in tableaux(a)]
    guard = hb.fourier(4, 0.).T[:, [labels.index((p, D)) for p in tableaux((2, 2))]]
    # Sorting by the last value groups the five choices of the data slot.
    words = list(permutations(range(5)))
    order = sorted(range(len(words)), key=lambda i: words[i][-1])
    image = hb.fourier(5, 0.)[:, order] @ np.kron(np.eye(5), guard)
    shapes = [a for a in hb.shapes(5) for _ in range(len(tableaux(a))**2)]
    outside = [max(a[0], len(a)) > 3 for a in shapes]
    np.testing.assert_allclose(image[outside], 0., atol=1e-13)
    np.testing.assert_allclose(image.T @ image, np.eye(10), atol=1e-13)
