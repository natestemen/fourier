"""Word, coherence, probability, cleanup, and accounting tests for signed logs."""
from decimal import Decimal, localcontext
from itertools import combinations, product
from math import prod
from random import Random

import numpy as np
import pytest

from experiments import qft_table_tradeoff as qt


def test_measured_and_corrects_phases_for_both_outcomes():
    # Compare the Kraus operators to I/sqrt(2) including relative phases.
    hadamard = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    phase = np.exp(1j*np.pi/4)
    for a, b in product(range(2), repeat=2):
        target = hadamard[:, 0].astype(complex)
        for bit, power in [(b, 1), (a, -1), (b, 1), (0, -1)]:
            target[1] *= phase**power
            if bit:
                target = target[::-1]
        target = np.diag([1, -1j]) @ hadamard @ target
        assert np.allclose(target, np.eye(2)[:, a*b])
        for outcome in (0, 1):
            corrected = (hadamard @ target)[outcome] * (-1)**(outcome*a*b)
            assert abs(corrected-1/np.sqrt(2)) < 1e-14


def test_odd_log_and_signed_pair_histogram():
    with localcontext() as context:
        context.prec = 85
        for gap in [1, 2, 3, 24, 1000, 1 << 20, 999_998]:
            exact = Decimal(gap).ln()/Decimal(2).ln()
            assert abs(qt._odd_log(gap, 90)-exact*2**90) <= 2
    for gap in range(512):
        assert qt._odd_log(gap, 73) == qt._log_entry(gap, 73)
    for k in range(1, 20):
        hist = qt._signed_histogram(100, k)
        assert sum(hist.values()) == k*k+k*(k-1)//2
        assert sum(v*ends for (_, ends), v in hist.items()) == k*(2*k-1)
    assert qt._lookup(10_000, 90, 7)[1]


def _check_sampler(n, k, b, x, y, rows=None):
    d = (2*n).bit_length()
    if rows is None:
        rows = qt.proposal(n, k, d, b, x, y)
    denom = 1 << ((k-1).bit_length()+3)
    assert sum(row.width for row in rows) < denom
    m = sum(x)-sum(y)
    with localcontext() as context:
        context.prec = 100
        target, initial = [], []
        for i, (r, site) in enumerate(zip(rows, x, strict=True)):
            num = prod(abs(site-z) for z in y)
            den = m*prod(abs(site-z) for z in x if z != site)
            probability = Decimal(num)/den
            assert abs(r.log_probability - probability.ln()/Decimal(2).ln()*2**(b+qt.GUARD)) < 1
            assert 0 < r.acceptance <= 1
            target.append(probability.sqrt())
            initial.append((Decimal(r.width)/denom).sqrt() *
                           r.acceptance.numerator/r.acceptance.denominator)
        # One round maps g -> (3-4p)g and bad -> (1-4p)bad, including leakage.
        p = sum(v*v for v in initial)
        error = sum(((3-4*p)*g-t)**2 for g, t in zip(initial, target))
        error += (1-4*p)**2*(1-p)
        assert error.sqrt()*2**b < 1


def test_signed_one_round_amplification_against_exact_probabilities():
    for active in range(1, 5):
        for nodes in combinations(range(48, 56), 2*active):
            _check_sampler(50, 5, 16, nodes[1::2], nodes[::2])
    n = 10_000
    # Staircase with a long first row and a long column, crossing zero.
    shape = [1999]+list(range(119, 0, -1))+[1]*861
    assert sum(shape) == n
    x = tuple(n+z-i-1 for i, z in enumerate(shape)
              if i == len(shape)-1 or z > shape[i+1])[::-1]
    _check_sampler(n, 141, 80, x, tuple(z-1 for z in x))


def test_incremental_exact_integer_invariant_and_terminal_cleanup():
    rng = Random(417)
    for k in (1, 3, 10, 32):
        nodes = sorted(rng.sample(range(8*k), 2*k))
        x, y = tuple(nodes[1::2]), tuple(nodes[::2])
        frac = 83
        logs = qt._raw_logs(x, y, frac)
        while x != y:
            choices = [i for i in range(k) if x[i] != y[i]]
            i = rng.choice(choices)
            x, logs = qt.decrement(x, y, logs, i, frac)
            assert logs == qt._raw_logs(x, y, frac)
            live = [j for j in range(k) if x[j] != y[j]]
            compact = qt._raw_logs([x[j] for j in live], [y[j] for j in live], frac)
            assert tuple(logs[j] for j in live) == compact
        assert logs == (0,)*k
        with pytest.raises(ValueError):
            qt.decrement(x, y, logs, 0, frac)


def test_exhausted_intervals_keep_their_slots_but_never_receive_mass():
    n, k, b = 50, 4, 16
    d = (2*n).bit_length()
    x, y = (47, 50, 54, 59), (45, 49, 52, 57)
    frac = b+qt.GUARD+(2*k-1).bit_length()+3
    logs = qt._raw_logs(x, y, frac)
    for index in (1, 2, 2, 0, 3, 0, 3):
        samples = qt.incremental_proposal(d, b, x, y, logs)
        live = [i for i, row in samples]
        assert live == [i for i in range(k) if x[i] > y[i]]
        _check_sampler(n, k, b, [x[i] for i in live], [y[i] for i in live],
                       [row for i, row in samples])
        x, logs = qt.decrement(x, y, logs, index, frac)
    assert qt.incremental_proposal(d, b, x, y, logs) == ()


def test_repriced_components_and_peak_scratch():
    results = qt.benchmark()
    stream, retained = next(results), next(results)
    assert stream['n'] == retained['n'] == 100
    assert retained['star'] < stream['star'] < stream['old_star']
    assert stream['components_qubits'] < retained['components_qubits']
    assert stream['signed_with_sampler'] < stream['old_signed_tables']
    assert stream['new_grid_partial'] == 1_700_144_566
    assert retained['new_grid_partial'] == 1_497_791_398
    assert qt.signed(100, 1, 8, 16) == qt.Cost()
    initial = qt.incremental(100, 10, 8, 40, 10)
    longer = qt.incremental(100, 10, 8, 40, 100)
    assert initial.qubits == longer.qubits
    assert initial.toffoli < longer.toffoli < 10*initial.toffoli
    assert 4*initial.toffoli <= initial.t
    assert 4*initial.toffoli <= initial.two_qubit
    # Keep nonzero-leakage signal wires disjoint from AND targets.
    assert qt.Cost(qubits=17, exposed=12).then(qt.Cost(qubits=10)).qubits == 22
