"""Order, seed changes, endpoint grouping and contraction of the slab-free schedule."""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from slab_free import (CONTRACTION, FRAME_FACTOR, M, blocks, exchange, fractions, group_keys,
                       local_bits, public_keys, ranked_caps)
from streaming_induction import partitions
from three_halves import scales


@pytest.mark.parametrize('extremes', [False, True])
def test_rolling_merges_and_single_grouped_cut(extremes):
    for l, r, t in product((1, 2, 4), (1, 3, 5), (2, 3, 7)):
        keys = tuple(range(t))
        a, b = blocks(0, l, keys), blocks(1, r, keys)
        signs, events = exchange(l, r, keys, extremes=extremes)
        order = list(sum(a+b, ()))
        turns, virtual = Counter(), Counter()
        cross = Counter()
        for kind, x, y in ((e.kind, e.left, e.right) for e in events):
            if kind == 'turn':
                assert len({u[:2] for u in x}) <= 1
                for u in x:
                    signs[u] = 'H' if signs[u] == 'V' else 'V'
                    turns[u] += 1
                continue
            i = order.index(x[0])
            assert tuple(order[i:i+len(x+y)]) == x+y
            order[i:i+len(x+y)] = y+x
            for u, v in product(x, y):
                if u.side != v.side:
                    cross[u, v] += 1
                if kind == 'mixed':
                    assert signs[u] != signs[v]
                    assert u.key <= v.key if signs[u] == 'H' else v.key <= u.key
                else:
                    assert kind == signs[u]+signs[v]
                    assert u.key == v.key == (0 if kind == 'HH' else t-1)
            if kind != 'mixed':
                virtual[kind] += 1
                assert (len(x), len(y)) == (l, r)
        assert order == list(sum(b+a, ()))
        assert cross == Counter(product(sum(a, ()), sum(b, ())))
        assert virtual == (Counter(HH=1, VV=1) if extremes else Counter())
        assert max(turns.values(), default=0) <= 3
        assert all(not extremes or u.key not in (0, t-1) for u in turns)


def test_rank_and_collapsed_keys():
    for w in range(1, 18):
        caps = ranked_caps(w)
        for n in range(1, w+1):
            for shape in partitions(n):
                lengths = [sum(shape[h-1:2*h-1]) for h in (1 << j for j in range(len(caps)))]
                assert all(x <= v for x, v in zip(sorted(lengths, reverse=True), caps))
        for z in range(1, 2*w+3):
            if z*z <= w:
                with pytest.raises(ValueError):
                    public_keys(w, z)
                continue
            keys = public_keys(w, z)
            assert sorted(keys) == list(keys)
            groups = group_keys(w, z)
            assert groups[0] == -1 and groups[-1] == w.bit_length()
            assert set(groups[1:-1]) == set(keys) - {-1, w.bit_length()}
            signs, steps = exchange(2, 3, groups, extremes=True)
            assert sum(e.kind in ('HH', 'VV') for e in steps) == 2
            assert all(signs[u] == 'H' for u in signs if u.key == -1)
            assert all(signs[u] == 'V' for u in signs if u.key == w.bit_length())
            for j, k in enumerate(keys):
                if k == -1:
                    assert (1 << j)*z <= w
                elif k == w.bit_length():
                    assert (w >> j)*z <= w
                else:
                    assert max(1 << j, w >> j) < z


@pytest.mark.parametrize("a", [71, 100, 150])
def test_distinct_capacities_at_the_virtual_cut(a):
    # All blocks can be single rows in the low tie. The rounded outer
    # endpoint (3b/2) is unchanged, so all b real letters can be active.
    b = 2**(5*a)
    ambient, w = b*b, b//M
    spec = scales(ambient, b)
    z, ell = spec.target, spec.rounding
    assert not spec.direct and public_keys(w, z)[0] == -1
    assert (3*b//2) % ell == 0 and w % z == 0
    pieces = M*(w//z)
    # Here sqrt(ambient) = b. Only the virtual cells need that capacity.
    assert ell*b == z*z
    assert ell*pieces*b == b*z
    assert pieces*z == b <= z*z
    assert b*b == 2**a * (b*z)  # loss if every real slot also used sqrt(ambient)


def test_symbolic_weights_and_precision():
    assert max(fractions().values()) == CONTRACTION == F(39, 40)
    assert FRAME_FACTOR == 16000
    for b in (M, M+1, 2*M-1, M*17+93, 2**4096+1):
        w = b//M
        for a in (0, 1, b//3, b//2, b):
            c = (a+w-1)//w + (b-a+w-1)//w
            assert c*w <= b+2*w and w*M <= b
        for v in ((b+1)//2, b-2*(b//4)):
            assert v*100 <= 51*b
        for slots in (1, 13, b*b):
            bits = local_bits(b, 20, slots)
            assert (2*FRAME_FACTOR*slots)**2*b**3 <= 2**(2*(bits-20))
