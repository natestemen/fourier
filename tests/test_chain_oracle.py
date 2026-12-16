"""Rational reference for the chain-local logarithm and moment calculation."""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
from math import prod

import pytest


def _summaries(chains, d, bits):
    order = bits+8+(2*len(chains)).bit_length()
    endpoints = [(v, e) for left, right in chains for v, e in [(left, -1), (right+1, 1)]]
    result = [[] for _ in chains]
    for level in range(d):
        w = 1 << level
        sources = defaultdict(list)
        for s, e in endpoints:
            sources[s//w].append((s, e))
        moments = {}
        for f, group in sources.items():
            center = 2*f*w+w-1
            moments[f] = tuple(sum(e*(2*s-center)**r for s, e in group) for r in range(order+1))
        for i, (left, right) in enumerate(chains):
            low, high = left//w, right//w
            slots = [low+j for j in range(4)]+[high-j for j in range(4)]
            for j, box in enumerate(slots):
                if not low <= box <= high or box in slots[:j]:
                    continue
                for offset in (-3, -2, 2, 3):
                    f = box+offset
                    if abs(f//2-box//2) == 1 and f in moments:
                        result[i].append((w, box, f, moments[f]))
    return result


def _log_series(x, terms):
    z = (x-1)/(x+1)
    return 2*sum(z**(2*j+1)/(2*j+1) for j in range(terms))


def _weight(summary, q, d, bits):
    # Every term reads only the local summary and public widths.
    value = Fraction()
    for w, box, f, moments in summary:
        if q//w != box:
            continue
        diff = 2*q-(2*f*w+w-1)
        terms = len(moments)-1+d.bit_length()+2
        h = abs(diff).bit_length()-2
        z = Fraction(abs(diff), 2 << h)
        assert 1 <= z < 2
        value += moments[0]*(h*_log_series(Fraction(2), terms)+_log_series(z, terms))
        value -= sum(Fraction(a, r*diff**r) for r, a in enumerate(moments[1:], 1))
    repeat = 1 << d.bit_length()
    v = bits+10+d.bit_length()
    term = exp = Fraction(1)
    for j in range(1, v+1):
        term *= value/(repeat*j)
        exp += term
    scale = 1 << (bits+d+4)
    return Fraction((exp**repeat*scale)//1, scale)


def _reference(chains, q):
    return Fraction(prod(abs(z+1-q) for _, z in chains),
                    prod(abs(z-q) for z, _ in chains if z != q))


def _chains(mask):
    result = []
    for i, present in enumerate(mask):
        if not present:
            continue
        if result and result[-1][1]+1 == i:
            result[-1] = (result[-1][0], i)
        else:
            result.append((i, i))
    return result


def test_every_short_chain_configuration_has_unique_endpoint_coverage():
    for mask in product((0, 1), repeat=9):
        chains = _chains(mask)
        summaries = _summaries(chains, 4, 2)
        sites = [j for j, live in enumerate(mask) if live]
        endpoints = [v for low, high in chains for v in (low, high+1)]
        for (low, high), summary in zip(chains, summaries):
            for q in range(low, high+1):
                covered = Counter()
                for w, box, f, _ in summary:
                    if q//w == box:
                        covered.update(s for s in endpoints if s//w == f)
                assert covered == Counter(s for s in endpoints if abs(s-q) > 1)
                assert _reference(chains, q) == prod(Fraction(s-q+1, s-q) for s in sites
                                                      if s not in (q, q-1))


@pytest.mark.parametrize("bits", [1, 6, 16])
def test_chain_local_weights_include_interiors_and_zero_charge_boxes(bits):
    chains = [(0, 2), (4, 4), (8, 13), (17, 19), (25, 25), (31, 31), (39, 48)]
    summaries = _summaries(chains, 6, bits)
    assert any(m[0] == 0 and m[1] != 0 for table in summaries for _, _, _, m in table)
    for (low, high), table in zip(chains, summaries):
        for q in range(low, high+1):
            exact = _reference(chains, q)
            assert abs(_weight(table, q, 6, bits)/exact-1) < Fraction(1, 1 << bits)


def test_single_large_chain_uses_only_boundary_records():
    d, bits = 34, 9
    chains = [(0, 0), (3, 2**d-4), (2**d-2, 2**d-2)]
    tables = _summaries(chains, d, bits)
    assert all(len(table) <= 8*4*d for table in tables)
    for q in (3, 4, 2**(d-1), 2**d-5, 2**d-4):
        exact = _reference(chains, q)
        assert abs(_weight(tables[1], q, d, bits)/exact-1) < Fraction(1, 1 << bits)
