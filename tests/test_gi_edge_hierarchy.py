"""Independent finite checks of the copy hierarchy on actual ordered-edge scores."""

from fractions import Fraction
from itertools import permutations, product
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from gi_edge_benchmark import exact_one_copy
from gi_phase_readout import instance
from gi_point_signal import baseline_edge_law, fourier_point_bias, twirled_law


def _tensor(factors):
    out = sparse.csr_matrix([[1.]])
    for factor in factors:
        out = sparse.kron(out, factor, format='csr')
    return out


@pytest.mark.parametrize('m,ell', [(2, 3), (3, 2)])
def test_every_parent_edge_likelihood_and_lift_positive_trace(m, ell):
    group, shifts, tau, hidden = instance(m, 1)
    ps = [group[k][0] for k in shifts]
    d = len(tau)
    one, full = sparse.eye(d, format='csr'), sparse.eye(d**ell, format='csr')
    actions = [sparse.csr_matrix(d*rho) - one for rho in hidden]
    physical = [_tensor([sparse.csr_matrix(d*rho)] * ell) for rho in hidden]
    for i, j in product(range(m), repeat=2):
        candidates = [k for k, p in enumerate(ps) if p[i] == j]
        score = full.copy()
        for mask in range(1, 1 << ell):
            c = sum(_tensor([actions[k] if mask & (1 << a) else one for a in range(ell)])
                    for k in candidates) / len(candidates)
            # These small child groups have spectrum in {-1,0,1},
            # verified directly here, so C_+ = (C²+C)/2.  The check uses
            # the full sparse matrix, not equivalence to a free action.
            assert sparse.linalg.norm(c @ c @ c - c) < 1e-12
            trace_pos = ((c @ c + c).diagonal()).sum() / (2*d**ell)
            assert trace_pos == pytest.approx(float(m * fourier_point_bias(m)))
            score += c
        actual = sum(physical[k] for k in candidates) / len(ps)
        assert sparse.linalg.norm(score/m - actual) < 1e-12


@pytest.mark.parametrize('m', [2, 3, 4, 6, 8, 10, 12])
def test_exact_one_copy_optimum_within_hierarchy(m):
    upper = m**2 * fourier_point_bias(m)
    assert exact_one_copy(m) - Fraction(1, m) <= upper
    if m >= 8:
        # Bound is not always vacuous: it beats even the trivial upper
        # bound 1−1/m here without using a known optimal measurement.
        assert upper < 1 - Fraction(1, m)


def test_signed_two_cell_tv_and_adaptive_pair_only_transcript():
    m = 3
    ps = tuple(permutations(range(m)))
    edges = list(product(range(m), repeat=2))
    uni, chance = Fraction(1, m**2), Fraction(1, m)
    # Force the physical one-copy sampler to use source 0, retaining an
    # asymmetric raw output. For the second kernel cyclically shift every
    # destination before twirling; its edge bias is genuinely negative.
    laws = []
    for shift in (0, 1):
        raw = {s: {(0, (j+shift) % m): m*mass for (i, j), mass in baseline_edge_law(s).items()
                   if i == 0} for s in ps}
        laws.append({s: twirled_law(s, raw) for s in ps})
    delta = [sum(sum(law[s][i, s[i]] for i in range(m)) for s in ps)/len(ps)-chance
             for law in laws]
    assert delta[0] > 0 > delta[1]
    for k, table in enumerate(laws):
        for s, law in table.items():
            assert sum(abs(law[e]-uni) for e in edges)/2 == abs(delta[k])
            for i, j in edges:
                assert law[i, j] == ((chance + delta[k])/m if s[i] == j
                                     else (1-chance-delta[k])/(m*(m-1)))
    # History-dependent choice of the second kernel. Compare to the same
    # policy fed independent uniform pairs. Its output need not be uniform:
    # this deliberately biased postprocessor forces (0,0) on some histories.
    def report(e, f):
        return (0,0) if e[0] == e[1] else f
    success = ref_success = mean_tv = Fraction(0)
    for s in ps:
        tv = p = q = step_cost = Fraction(0)
        for e in edges:
            k = int(e[0] != e[1])
            step_cost += laws[0][s][e]*abs(delta[k])
            for f in edges:
                raw = laws[0][s][e]*laws[k][s][f]
                ref = uni**2
                tv += abs(raw-ref)/2
                i,j = report(e,f)
                if s[i] == j:
                    p += raw
                    q += ref
        assert tv <= abs(delta[0]) + step_cost
        assert abs(p-q) <= tv
        success += p/len(ps)
        ref_success += q/len(ps)
        mean_tv += tv/len(ps)
    assert ref_success == chance and abs(success-chance) <= mean_tv


def test_history_dependent_copy_budget_aggregation():
    # Exhaust all paths respecting a five-copy cap and block size at most three.
    # Early stopping and unequal final blocks must not cost an extra round.
    cap, ell = 5, 3
    for rounds in range(1, cap+1):
        for blocks in product(range(1, ell+1), repeat=rounds):
            if sum(blocks) <= cap:
                assert sum(2**b-1 for b in blocks) <= Fraction(cap*(2**ell-1), ell)
