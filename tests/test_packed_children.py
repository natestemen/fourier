"""Full dense induction columns and public clock bounds for saved seeds."""
from collections import Counter
from fractions import Fraction
from math import factorial, isqrt, pi, sin, sqrt

import numpy as np
import pytest

from experiments.alternative_qft_probe import (
    dimension, partitions, representation, tableaux, young_generator,
)
from experiments.direct_clifford_cost import direct_core
from experiments.packed_children import (
    _histogram, _odd, attenuation, child_cost, commands, hook_ratio, schedule_blocks,
    seed, sine_square, waves,
)
from experiments.shared_table_cost import compare, schedule


def _shape(prefix):
    rows = Counter(i for i, j in prefix)
    return tuple(rows[i] for i in range(1, len(rows)+1))


@pytest.mark.parametrize("kind", ["row", "column", "bands"])
def test_dimension_envelopes_on_all_prefixes_and_rounded_tables(kind):
    for n in range(1, 16):
        for shape in partitions(n):
            boxes = seed(shape, kind)
            for m in range(1, n+1):
                prefix = boxes[:m]
                i, j = prefix[-1]
                ratio = Fraction(dimension(_shape(prefix)), dimension(_shape(prefix[:-1])))
                assert ratio == hook_ratio(prefix)
                c = waves(m, i, j, kind)
                assert _odd(ratio.numerator, ratio.denominator) <= c <= 2*isqrt(m-1)+3
                assert c % 2 and c >= 3
                assert 0 <= ratio*(1 << 20)-hook_ratio(prefix, 20) < m
                value = float(ratio)*sin(pi/(2*c))**2
                assert abs(value*(1 << 20)-attenuation(prefix, kind, 20)) <= 2*m+1
                assert c <= waves(n+3, i, j, kind)


@pytest.mark.parametrize("bands", [False, True])
def test_histogram_calendar_and_zero_extension(bands):
    kind = "bands" if bands else "row"
    for h in range(1, 65):
        expected = Counter(waves(h, i, j, kind)
                           for i in range(1, h+1) for j in range(1, 1+h//i))
        assert dict(_histogram(h, bands)) == expected
    for n in range(18):
        for shape in partitions(n):
            clock = list(commands(shape, kind))
            use = Counter(t.stage for t in clock)
            assert [t.stage for t in clock if t.final] == list(range(n, 1, -1))
            assert all(not t.inverse for t in clock if t.final)
            for v in (max(1, n), n+3, n+44):
                blocks = schedule_blocks(v, bands)
                assert sum(hi-lo for lo, hi, _ in blocks) == v-1
                for lo, hi, ticks in blocks:
                    assert sum(use[m] for m in range(lo+1, hi+1)) <= ticks


@pytest.mark.parametrize("bits", [8, 40, 120, 160])
def test_public_factor_certificate(bits):
    for c in (3, 5, 13, 51, 247, 1311):
        x = sine_square(c, bits)
        # The integer certificate in sine_square uses exact rationals.
        assert abs(x / (1 << bits)-sin(pi/(2*c))**2) < 2.**-bits+1e-15
    assert sine_square(3, bits) == 1 << (bits-2)


def _project(mu, added, c):
    """Emit dense W I, then reflect in its image and the signal sector."""
    m = sum(mu)
    labels = tableaux(mu)
    height = len(labels)
    last = [r == added for *_, r in labels]
    valid = [q[:-1] for q in labels if q[-1] == added]
    ratio = height/len(valid)
    # Build ascending-generator sweeps. Use neither representation() nor
    # the induction reference for the projected matrix itself.
    act = []
    for t in range(1, m+1):
        a = np.eye(height)
        for j in range(t, m):
            a = young_generator(mu, j) @ a
        act.append(a)
    signal = sqrt(ratio)*sin(pi/(2*c))
    basis = np.vstack(act)/sqrt(m)
    launch = np.vstack((signal*basis, sqrt(1-signal**2)*basis))
    target = np.array(last*m+[False]*(m*height))
    state = launch.copy()
    for _ in range((c-1)//2):
        state[~target] *= -1
        state = state-2*launch @ (launch.T @ state)
    np.testing.assert_allclose(state[~target], 0, atol=2e-13)
    np.testing.assert_allclose(state.T @ state, np.eye(height), atol=2e-13)
    return state[target].reshape((m, len(valid), height)), valid


@pytest.mark.parametrize("kind", ["row", "column", "bands"])
def test_all_known_inverse_fourier_columns_including_phases_and_cleanup(kind):
    from itertools import permutations

    for n in range(2, 6):
        for shape in partitions(n):
            boxes = seed(shape, kind)
            word = tuple(x for x, y in boxes)
            stages = {}
            for m in range(n, 1, -1):
                mu = _shape(boxes[:m])
                row, col = boxes[m-1]
                stage, valid = _project(mu, row, waves(m, row, col, kind))
                assert tuple(valid) == tableaux(_shape(boxes[:m-1]))
                stages[m] = stage
            index = tableaux(shape).index(word)
            for g in permutations(range(1, n+1)):
                h = g
                matrix = np.eye(dimension(shape))
                for m in range(n, 1, -1):
                    t = h[-1]
                    matrix = stages[m][t-1] @ matrix
                    h = tuple(x-int(x > t) for x in h[:-1])
                expected = representation(shape, g)[:, index]*sqrt(dimension(shape)/factorial(n))
                np.testing.assert_allclose(matrix[0], expected, atol=2e-13)


@pytest.mark.parametrize("relative", [False, True])
def test_child_saving_keeps_unknown_index_cost_and_original_precision(relative):
    n, m = 10000, 5
    g = compare(n, m)
    cfg = schedule(g)
    def old(v):
        return direct_core(v, cfg.child_bits, cfg.weight_bits, s=n.bit_length()+2,
                           mass=cfg.child_mass_bits, normalize=True, one_line=False,
                           relative=relative)
    trial = child_cost(n, m, cfg, relative=relative)
    full = [old(v) for v in (g.width, g.width)+g.band_caps]
    assert trial.ordinary == 4*m*old(g.width).total
    assert trial.angle_bits == cfg.child_bits
    assert trial.total < .71*4*m*sum(t.total for t in full)
    assert trial.calls < .70*4*m*sum(t.generator_calls for t in full)
    assert 0 < trial.generator_rotation_gates < trial.total


def test_reject_invalid_inputs():
    for bad in [(2, 3), (0,), (-2,)]:
        with pytest.raises(ValueError):
            seed(bad)
    with pytest.raises(ValueError):
        schedule_blocks(0)
    with pytest.raises(ValueError):
        waves(4, 2, 3)
    with pytest.raises(ValueError):
        sine_square(4, 120)
