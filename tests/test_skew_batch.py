"""Exact envelope checks and independent signed vector comparisons."""

from fractions import Fraction as F
from itertools import combinations, permutations
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from pieri_stream import skew_weight  # noqa: E402
from skew_batch import Batch, batch_size, batches, exact_weight, offset_weight, residue, signed_coeff  # noqa: E402


def test_all_small_chains_and_history_weight_envelopes():
    # Deliberately stress nontrivial t on tiny strips. The single-round
    # guarantee is tested separately at the public choice of t.
    for k in range(1, 8):
        for d in combinations(range(8), k):
            b = Batch(d, k, 3, width=3)
            for l, u in b.chains:
                assert b.raw[l] == exact_weight(d, l)
                for x in range(l, u+1):
                    assert b.raw[x] <= 2*b.raw[l]
            seen = set()
            total = 0
            for word, p, q in b.histories():
                total += p
                assert q > 0
                for j in range(b.t):
                    s = word[:j]
                    if s in seen:
                        continue
                    seen.add(s)
                    remaining = tuple(x for x in d if x not in s)
                    assert sum(residue(s, p) for p in s) == j
                    assert all(residue(s, p) >= 0 for p in s)
                    w = b.normalizer(s)
                    assert k-j <= w <= k-j+4*b.C*j*b.bits
                    table = {head: b.active(s, head) for head in b.heads(s)}
                    for x in d:
                        assert b.active(s, x) == exact_weight(remaining, x)
                        assert b.active(s, x) <= sum(b.sources(s, x))
                        if b.active(s, x):
                            nxt = s+(x,)
                            assert b.update_heads(table, s, x) == {
                                head: b.active(nxt, head) for head in b.heads(nxt)}
            assert total == 1


def test_overlapping_light_and_offset_labels_are_uncomputed_before_grover():
    # Real public T=3. The long first chain is heavy, the singleton is light.
    # Only the true prefixes need enumeration despite the 27-bit offset draw.
    d = tuple(range(127))+(128,)
    b = Batch(d, 8192, 27)
    assert b.T == b.t == 3
    assert b.heavy == {0: 126} and set(b.base) == {128}
    assert list(b.heads((0, 1))) == [2]
    assert all(x > 0 for x in b.sources((0,), 128)[1:])
    assert all(p <= 4*q for _, p, q in b.histories())
    assert b.check_amplification() < 5e-15
    # Offsets can also hit absent labels, which are rejected at the end.
    assert sum(b.sources((0,), 129)) > 0 == b.active((0,), 129)
    assert sum(q for _, _, q in b.histories()) < 1


def test_sources_include_blocked_light_successors_and_repeated_draws():
    d = (0, 2, 4, 5, 7, 8, 9, 10)
    b = Batch(d, 8, 4, width=36)
    assert b.base and 5 not in b.base and 5 not in b.heavy
    assert b.active((4,), 5) > 0
    assert sum(b.sources((4,), 5)) >= b.active((4,), 5)
    assert b.active((4,), 4) == 0 and sum(b.sources((4,), 4)) > 0
    assert b.active((4,), 10) == 0 and sum(b.sources((4,), 10)) > 0
    assert sum(offset_weight(q, 4) for q in range(1, 16)) == 4


@pytest.mark.parametrize("sign", (-1, 1))
def test_batched_amplitudes_against_the_independent_pair_product(sign):
    for contents in ((), (-3,), (-2, -1, 3, 5), (-4, -3, 0, 2, 3, 6)):
        norm = 0
        for order in permutations(contents):
            amp = signed_coeff(order, sign, 3)
            assert abs(amp-skew_weight(order, sign)) < 1e-13
            norm += amp**2
        assert abs(norm-1) < 1e-12


def test_public_batch_slots_and_constant_envelope_ratio():
    for m, bits in ((1, 1), (81, 10), (8192, 27), (10**10, 72), (10**16, 130)):
        t = batch_size(m, bits)
        if t > 1:
            assert F(4*t**3*bits, m) <= F(1, 2)
        for h in (1, t, 2*t-1, 20*t+5):
            for start in (0, 1, h//2, h):
                k = start
                for _ in range(batches(h, t)):
                    k -= min(t, max(1, k//2)) if k else 0
                assert k == 0
