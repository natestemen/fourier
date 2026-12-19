"""Exercise area-aligned odd products, memory recycling and clean reversal."""
from fractions import Fraction
from itertools import product
from math import prod
from random import Random

import pytest

from experiments import stream_masses as sm
from experiments.normalized_masses import Layout, table_cost, table_space
from experiments.open_cell_cost import events, toggles
from experiments.reversible_gate_ir import Circuit, basis_index, word_value
from experiments.shared_lookup_cost import GateCount
from experiments.strip_frontier import intervals


def _parts(size, cap):
    if size == 0:
        yield ()
    for i in range(1, min(size, cap)+1):
        for tail in _parts(size-i, i):
            yield (i,)+tail


def test_the_area_promise_on_all_small_interlacings_and_strips():
    n = 9
    shapes = [shape for size in range(n+1) for shape in _parts(size, n)]
    words = {a: toggles(a, n) for a in shapes}
    seen = [0, 0]

    def check(x, y, star):
        if not x:
            return
        # Extra empty slots are important when the active count is coherent.
        L = Layout(len(x)+2, (2*n).bit_length(), 5, star)
        sm.residues(L, x+[0, 0], y+[0, 0], len(x), area=n)
        seen[int(star)] += 1

    for r, s in product(shapes, repeat=2):
        a, b = r+(0,)*(n-len(r)), s+(0,)*(n-len(s)+1)
        if all(b[i]+1 >= a[i] >= b[i+1] for i in range(n)):
            geom = events(words[r], words[s])
            check([e.site for e in reversed(geom) if e.free(True)],
                  [e.site for e in reversed(geom) if e.free(False)], True)
        if all(b[i] >= a[i] >= b[i+1] for i in range(n)):
            strip = intervals(words[r], words[s], n)
            check([v for _, v, _ in strip], [u for u, _, _ in strip], False)
    assert min(seen) > 100


@pytest.mark.parametrize("unit", [False, True])
def test_booth_product_all_sign_patterns(unit):
    rng = Random(8238)
    for p, width in ((8, 2), (8, 5), (8, 6), (9, 9), (10, 10), (94, 21), (94, 22)):
        c = Circuit()
        a, b = c.allocate(p), c.allocate(width)
        value = sm._multiply(c, a, b, unit)
        expected, work, booth = sm._multiplier(p, width, unit)
        assert (width < 21 or booth)
        assert c.qubit_count == p+width+work
        assert expected == GateCount(**c.gate_counts)
        inputs = (range(1 << width) if width <= 6 else
                  [0, 1, 2, 3, (1 << width)-1, (1 << width)//3, (1 << width)*2//3]
                  + [rng.getrandbits(width) for _ in range(6)])
        for v in inputs:
            u = rng.getrandbits(p)
            if unit:
                u |= (1 << (p-1))+1
            index, _ = c.simulate_basis(basis_index([(a, u), (b, v)]))
            assert word_value(index, value) == u*v


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("star,left", [(False, True), (True, False)])
@pytest.mark.parametrize("area", [None, 29])
def test_gate_count_peak_and_full_reversal(stream, star, left, area):
    L = Layout(3, 6, 2, star)
    options = dict(area=area, left_only=left, stream=stream)
    c = Circuit()
    coords = [c.allocate(L.d) for _ in range(L.nodes)]
    active = c.allocate(L.k.bit_length())
    initial = c.qubit_count
    out, first, second = sm.build(c, L, coords[:L.k], coords[L.k:], active, **options)
    plan = sm.plan(L, **options)
    assert 2*GateCount(**c.gate_counts) == plan.gates
    assert c.qubit_count-initial == plan.peak
    # Reallocate the entire claimed scratch pool. No retained wire may alias.
    clean = c.allocate(plan.peak-plan.retained)
    assert c.qubit_count-initial == plan.peak
    backward = c.inverse()
    for k in [0, 1, 2, 3]:
        # Disabled suffixes need not be sorted or disjoint.
        x = ([5, 31, 48] if star else [23, 31, 48])[:k]+[33]*(L.k-k)
        live_y = max(0, k-int(star))
        y = ([13, 32] if star else [5, 28, 32])[:live_y]+[33]*(L.nodes-L.k-live_y)
        values = sm.residues(L, x, y, k, area=area)
        before = basis_index(list(zip(coords, x+y))+[(active, k)])
        after, phase = c.simulate_basis(before)
        assert phase == 1 and backward.simulate_basis(after) == (before, 1)
        assert word_value(after, clean) == 0
        assert tuple(word_value(after, v) for v in out) == values[:len(out)]
        for sites, masses, prefix in [(x, values[:L.k], first), (y, values[L.k:], second)]:
            s = t = 0
            for site, mass, (total, moment) in zip(sites, masses, prefix):
                s += mass
                t += mass*site
                assert word_value(after, total) == s
                assert word_value(after, moment) == (0 if left else t)


@pytest.mark.parametrize("star", [False, True])
def test_odd_mantissas_against_exact_rational_products(star):
    rng = Random(293)
    for b in [1, 14, 80]:
        L = Layout(77, 22, b, star)
        sites = sorted(rng.sample(range(1 << L.d), L.nodes))
        x, y = sites[int(not star)::2], sites[int(star)::2]
        approx = sm.residues(L, x, y, L.k)
        for own, other, output in [(x, y, approx[:L.k]), (y, x, approx[L.k:])]:
            for site, v in zip(own, output, strict=True):
                true = Fraction(prod(abs(site-t) for t in other),
                                prod(abs(site-t) for t in own if t != site))
                assert abs(Fraction(v, 1 << (b+2*L.d))-true) <= true/(1 << b)


@pytest.mark.parametrize("left", [True, False])
def test_width_histogram_including_partial_endpoint_pairs(left):
    for k in range(1, 13):
        for star in [True, False]:
            L = Layout(k, 7, 3, star)
            cfg = sm.plan(L, area=55, left_only=left)
            slots = range(int(not star), L.nodes, 2) if left else range(L.nodes)
            width = 0
            for i, j in product(slots, range(L.nodes)):
                if i != j:
                    bound = sm._limit(55, min(i, j)) + sm._limit(55, L.nodes-1-max(i, j))
                    width += max(1, bound.bit_length())
            assert width == cfg.product_bits


def test_large_table_price():
    L = Layout(1581, 22, 80)
    cheap = sm.plan(L, area=1_250_000, stream=False)
    small = sm.plan(L, area=1_250_000)
    assert cheap.gates.total*2 < table_cost(L).total
    assert cheap.peak == cheap.retained
    assert small.retained < small.peak < table_space(L)//4000
    assert small.gates.total < table_cost(L).total
    assert small.peak == 11_486_625 and small.retained == 2_889_328


def test_area_alignment_is_a_real_promise():
    with pytest.raises(ValueError, match="translated area"):
        sm.plan(Layout(3, 5, 7), area=16)
    with pytest.raises(ValueError, match="area rank"):
        sm.residues(Layout(3, 5, 7), [1, 3, 5], [2, 4], 3, area=14)
