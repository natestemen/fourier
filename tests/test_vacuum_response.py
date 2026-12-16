"""Check register-level interference, amplification and matching recovery."""
from itertools import combinations
from pathlib import Path
from random import Random
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
from blade_correction import row_supports, schedule  # noqa: E402
from blade_weak import pairs, templates, transport  # noqa: E402
from vacuum_response import (  # noqa: E402
    count, decode, dummy, filter_records, forced_differences, grover_mean,
    integer_readout, law, marginals, shells, supports, trial, trial_data,
)


def hidden(n):
    return tuple(Random(0).sample(range(n), n))


@pytest.mark.parametrize("n", [8, 12, 16])
def test_uniform_count_and_dummy_shifts(n):
    histogram = np.zeros(n//4+1)
    for subset in combinations(range(n), n//2):
        j = sum(i in subset and i+1 in subset for i in range(0, n, 2))
        histogram[j] += 1
    np.testing.assert_allclose(histogram / histogram.sum(), law(n))
    h = hidden(n)
    for r in [4, n, 2*n]:
        for s in range(r//4+1):
            full = h + tuple(n+x for x in dummy(r, s))
            assert count(transport(pairs(n+r), full)) == count(transport(pairs(n), h))+s


@pytest.mark.parametrize("n", [16, 32, 64])
def test_integer_probes_and_full_recovery(n):
    h = hidden(n)
    for template in templates(n):
        m = transport(template, h)
        for packet in schedule(n):
            assert supports(m, packet) == row_supports(m, packet)
    assert decode(h) == h


@pytest.mark.parametrize("filtered", [False, True])
def test_all_marginals_from_one_product_experiment(filtered):
    m = transport(pairs(16), hidden(16))
    packet = schedule(16)[3]
    weights = shells(3, 3)
    a = np.random.default_rng(19).uniform(-1, 1, len(weights)+5)
    records = filter_records(a, .63) if filtered else np.exp(1j*a)
    data = trial_data(m, packet, records, weights)
    for t, p in [(0, .3), (43, .5), (245, 1/128)]:
        prob = trial(data, t, p)
        np.testing.assert_allclose(marginals(prob), forced_differences(data, t, p),
                                   atol=2e-14, rtol=0)
        if not filtered:
            assert prob.sum() == pytest.approx(1)


def test_single_central_level_reconstructs_all_three_matchings():
    # Tiny version with exact comparison records, six shifts and one marked level.
    weights = np.ones(6)/6
    response = np.zeros(11)
    response[5] = 1
    records = filter_records(response, .5)
    cache = {}
    p = 1/128

    def read(m, packet, t):
        key = m, packet
        if key not in cache:
            cache[key] = trial_data(m, packet, records, weights)
        prob = trial(cache[key], t, p)
        assert prob.sum() == pytest.approx(1/3)
        freq = marginals(prob)/(prob.sum()*p*(1-p))
        expected = integer_readout(m, packet, t)
        assert np.all(freq[expected == 0] < .2)
        assert np.all(freq[expected == 1] > .4)
        return (freq > .3).astype(int)

    assert decode(hidden(16), read) == hidden(16)


@pytest.mark.parametrize("a", [0, .00001, .21, .49, .832, 1])
def test_amplification_preserves_the_conditional_vector(a):
    rng = np.random.default_rng(78)
    good, bad = rng.normal(size=(2, 7))
    good /= np.linalg.norm(good)
    bad /= np.linalg.norm(bad)
    state = np.r_[np.sqrt(a)*good, np.sqrt(1-a)*bad]
    diffusion = 2*np.outer(state, state)-np.eye(len(state))
    probs = []
    for _ in range(53):
        probs.append(np.linalg.norm(state[:7])**2)
        np.testing.assert_allclose(state[:7], good*(good @ state[:7]), atol=2e-14)
        state[:7] *= -1
        state = diffusion @ state
    assert np.mean(probs) == pytest.approx(grover_mean(a, len(probs)), abs=5e-14)


def test_zero_correlation_and_weak_bias_bound():
    n = 4096
    mass = law(n)
    j = np.arange(len(mass))
    c, sign = np.cos(2*np.pi*j/3), (-1.)**j
    a = (c-(mass @ (sign*c))*sign)/2
    assert abs(mass @ (a*sign)) < 2e-16
    assert np.diff(a).dot(np.diff(a))/(len(a)-1) == pytest.approx(3/8, abs=.001)
    for b in [a, c, sign, sign*np.sign(j-n//8+4), np.tanh(j-n//8)]:
        assert 2*abs(mass @ (b*sign)) <= mass[:-1] @ abs(np.diff(b))+2*mass.max()+1e-14


@pytest.mark.parametrize("n", [16, 48, 112, 1024])
def test_threshold_for_all_counts(n):
    from vacuum_response import threshold_count

    for count_value in range(n//4+1):
        # The score may vary with the level even on one side of the threshold.
        history = []

        def positive(s):
            history.append(s)
            j = count_value + s
            score = (1 if j >= n//4 else -1) / (1+j % 7)
            return score > 0

        assert threshold_count(n, positive) == count_value
        assert len(history) <= (n//4).bit_length()


@pytest.mark.parametrize("n", [8, 10, 12])
def test_central_transposition_matrix_from_literal_exchanges(n):
    from vacuum_response import transposition_levels

    hist = np.zeros((n//4+1, n//4+1))
    for subset in combinations(range(n), n//2):
        z = [i in subset for i in range(n)]
        b = sum(z[i] and z[i+1] for i in range(0, n, 2))
        for i, j in combinations(range(n), 2):
            z[i], z[j] = z[j], z[i]
            c = sum(z[l] and z[l+1] for l in range(0, n, 2))
            hist[b, c] += 1
            z[i], z[j] = z[j], z[i]
    norm = np.sqrt(hist.sum(axis=1))
    walk = hist / np.outer(norm, norm)
    np.testing.assert_allclose(walk, transposition_levels(n), atol=1e-15)
    assert (walk @ walk)[n//8, n//8+1] > .1


@pytest.mark.parametrize("n,r", [(3, 4), (4, 4), (4, 8)])
def test_padded_transposition_leakage_is_scaled_isometry(n, r):
    from itertools import permutations
    from math import comb

    # Columns indexed by the prefix, rows stored sparsely by hidden permutations.
    size = n+r
    suffix = tuple(n+x for x in dummy(r, 1))
    inputs = list(permutations(range(n)))
    extend = {h+suffix: i for i, h in enumerate(inputs)}
    cross = {}
    prefix = np.zeros((len(inputs), len(inputs)))
    for h, column in extend.items():
        for a, b in combinations(range(size), 2):
            row = tuple(b if x == a else a if x == b else x for x in h)
            if row in extend:
                prefix[extend[row], column] += 1
            else:
                assert row not in cross
                cross[row] = column
    assert np.all(prefix.sum(axis=0) == comb(n, 2))
    gram = np.bincount(list(cross.values())) / comb(size, 2)**2
    np.testing.assert_allclose(gram, (comb(size, 2)-comb(n, 2))/comb(size, 2)**2)


def test_calibrated_probe_with_nonradial_systematic_errors():
    from vacuum_response import calibrated

    m = transport(pairs(16), hidden(16))
    packet = schedule(16)[6]
    p = 1/1024
    weights = shells(10, 4)
    a = np.sin(2*np.pi*np.arange(len(weights)+6)/3)
    base, shifted = [trial_data(m, packet, np.exp(1j*a[c:]), weights) for c in (0, 1)]
    rng = np.random.default_rng(82)
    # Persistent, address-dependent errors, with an order-one error on one word.
    perturbation = rng.uniform(-1.e-4, 1.e-4, size=base.shape)
    perturbation[95] = .8
    actual = base*np.exp(1j*perturbation)
    other = shifted*np.exp(-.5j*perturbation)
    for t in [0, 3, 4, 37, 202, 241]:
        expected = integer_readout(m, packet, t)
        answer, freq, b = calibrated(actual, other, t, p)
        np.testing.assert_array_equal(answer, expected)
        assert b > .01
        assert np.all(freq[expected == 0] < .07*p*(1-p)*b)
        assert np.all(freq[expected == 1] > .85*p*(1-p)*b)


def test_masking_corrects_adversarial_whole_words():
    from vacuum_response import corrected_column, settings

    packet = schedule(16)[2]
    m = transport(pairs(16), hidden(16))
    _, words = settings(len(packet))
    table = np.array([integer_readout(m, packet, t) for t in range(256)])
    bad = table.copy()
    bad[0] ^= 1
    bad[words[1]] ^= 1
    for word in words:
        result = corrected_column(lambda v: bad[v], word, range(256))
        np.testing.assert_array_equal(result, table[word] ^ table[0])
