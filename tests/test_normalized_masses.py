"""Check the finite normalized table independently of the asymptotic FMM."""
from fractions import Fraction
from math import prod
from random import Random

import pytest

from experiments.normalized_masses import Layout, build, residues, table_cost, table_space
from experiments.reversible_gate_ir import Circuit, basis_index, word_value
from experiments.shared_lookup_cost import GateCount


def nodes(L, a, rng):
    # No promises on inactive tails, including duplicates.
    sites = sorted(rng.sample(range(1 << L.d), max(0, 2*a-int(L.star))))
    x = sites[int(not L.star)::2]
    y = sites[int(L.star)::2]
    return x + [0]*(L.k-len(x)), y + [0]*(L.nodes-L.k-len(y))


@pytest.mark.parametrize("star", [True, False])
@pytest.mark.parametrize("k,d,b", [(1, 2, 1), (2, 4, 2), (3, 5, 3)])
def test_table_ir(star, k, d, b):
    rng = Random(44)
    L = Layout(k, d, b, star)
    c = Circuit()
    xy = [c.allocate(d) for _ in range(L.nodes)]
    count = c.allocate(k.bit_length())
    initial = c.qubit_count
    mass, first, second = build(c, L, xy[:k], xy[k:], count)
    assert 2*GateCount(**c.gate_counts) == table_cost(L)
    assert c.qubit_count - initial == table_space(L)
    inverse = c.inverse()
    for active in [0, 1, k, k, k]:
        x, y = nodes(L, active, rng)
        inputs = basis_index(list(zip(xy, x+y)) + [(count, active)])
        after, phase = c.simulate_basis(inputs)
        assert phase == 1
        assert inverse.simulate_basis(after) == (inputs, 1)
        values = residues(L, x, y, active)
        assert tuple(word_value(after, word) for word in mass) == values
        for coords, entries, prefix in [(x, values[:k], first), (y, values[k:], second)]:
            s = u = 0
            for site, z, (total, moment) in zip(coords, entries, prefix, strict=True):
                s += z
                u += z*site
                assert (word_value(after, total), word_value(after, moment)) == (s, u)


@pytest.mark.parametrize("star", [False, True])
@pytest.mark.parametrize("k,d,b", [(12, 9, 1), (64, 17, 8), (83, 21, 80)])
def test_relative_error_against_exact_gap_products(star, k, d, b):
    L = Layout(k, d, b, star)
    rng = Random(390)
    for live in (0, 1, k//2, k):
        x, y = nodes(L, live, rng)
        result = residues(L, x, y, live)
        a, z = x[:live], y[:max(live-int(star), 0)]
        for own, other, predicted in [(a, z, result[:k]), (z, a, result[k:])]:
            assert not any(predicted[len(own):])
            for site, word in zip(own, predicted):
                exact = Fraction(prod(abs(site-t) for t in other),
                                 prod(abs(site-t) for t in own if t != site))
                measured = Fraction(word, 1 << (b+2*d))
                assert 0 < word < 1 << L.mass
                assert abs(measured-exact) <= exact/(1 << b)


def test_bad_geometry():
    with pytest.raises(ValueError):
        residues(Layout(2, 4, 4), [2, 4], [1], 2)
    with pytest.raises(ValueError):
        Layout(0, 8, 2)
