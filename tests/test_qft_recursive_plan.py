from collections import Counter
from itertools import permutations
from math import comb
from random import Random

import pytest

from experiments import qft_recursive_plan as plan
from experiments.slab_crossover import compare


def _apply(n, word):
    order = list(range(n))
    for i in word:
        assert 0 <= i < n-1
        order[i], order[i+1] = order[i+1], order[i]
    return order


def test_odd_and_even_switch_controls():
    for n in range(2, 8):
        for perm in permutations(range(n)):
            assert plan.benes(perm, compact=True) == plan.benes(perm)
            order = _apply(n, plan.action_word(perm))
            assert [order[i] for i in perm] == list(range(n))


def test_compact_orbits_large_mixed_and_odd_dummy():
    rng = Random(283)
    for n in (63, 256, 1025, 4096):
        rank = rng.sample(range(n), n)
        assert plan._contract_minima(list(range(1, n)) + [0], rank) == [0] * n
        jump = list(range(n))
        jump[1:n//2] = rng.sample(jump[1:n//2], n//2 - 1)
        actual = plan._contract_minima(jump, rank)
        assert all(actual[i] == actual[j] for i, j in enumerate(jump))
        for i in range(n):
            if jump[i] == i:
                assert actual[i] == rank[i]
        perm = rng.sample(range(n), n)
        assert plan.benes(perm, compact=True) == plan.benes(perm)


def test_gather_exchange_sides_and_inversions():
    policy = plan.Policy(3, 4, 4, 2, 3, 4)
    for n in range(2, 120):
        word = list(plan.gather_word(n))
        assert _apply(n, word) == list(range(0, n, 2))+list(range(1, n, 2))
        call = plan.Call("G", n, 2*n)
        assert len(word) == plan.direct_switches(call)
        node = plan.expand(call, policy)
        assert node.switches+sum(plan.direct_switches(c)*m for c, m in node.children) == len(word)
        if n > 3:
            exchange, = (c for c, _ in node.children if c.op == "B")
            assert (exchange.left, exchange.b) == ((n+1)//4, (n+1)//2)


def test_ranked_fourier_and_action_counts_match_grid():
    for b, m in ((16, 3), (90, 4), (1000, 5)):
        policy = plan.Policy(m, 8, b-1, b, 3, 2)
        g = compare(b, m)
        nodes = list(plan.tree(b, policy))
        assert sum(n.switches*c for n, c in nodes) == g.unsorts+g.band_actions+g.chunk_actions
        brute = Counter((g.width, g.width, *g.band_caps))
        assert {n.call.b: c for n, c in nodes if n.terminal and n.call.op == "F"} == {
            v: 4*m*count for v, count in brute.items()}


def test_exchange_extremes_and_merges():
    for b in (20, 53, 120, 250, 2048):
        n = 4*b
        call = plan.Call("B", b, n, b//2)
        ex = plan.exchange(call, 4)
        assert (ex.z-1)**10 < n**3*b**2 <= ex.z**10
        assert (ex.ell-1)**10 < n*b**4 <= ex.ell**10
        assert ex.rectangles == 2*sum(x*ex.ell for x in ex.pieces)
        a, r = (plan.ceil_div(v, ex.width) for v in (call.left, call.b-call.left))
        keys = [(min(j, ex.width+1-j), ex.width//j)
                for i in range(ex.width.bit_length()) for j in [2**i]]
        strict = sum(v*h for i, (_, v) in enumerate(keys) for h, _ in keys[:i])
        full = sum(v*h for _, v in keys for h, _ in keys)
        # Central passes use min-key H against max-key V, not all H/V pairs.
        cross = sum(keys[min(i,j)][0]*keys[max(i,j)][1]
                    for i in range(len(keys)) for j in range(len(keys)))
        assert full >= cross
        assert ex.active.ribbons == 2*(comb(a, 2)+comb(r, 2))*strict + a*r*cross
        assert ex.active.visits == 2*(sum(range(2, a+1))+sum(range(2, r+1))+a+r)
    assert len(ex.pieces) == 2


def test_direct_threshold_equality_and_adjoint_multiplicity():
    p = plan.Policy(3, 2, 8, 4, 3, 2)
    assert plan.expand(plan.Call("B", 8, 256, 4), p).terminal
    assert not plan.expand(plan.Call("B", 8, 255, 4), p).terminal
    seen = Counter()

    def unfold(c):
        node = plan.expand(c, p)
        seen[node] += 1
        for child, m in node.children:
            for _ in range(m):
                unfold(child)

    unfold(plan.Call("F", 32))
    assert seen == dict(plan.tree(32, p))
    assert {n.call.op for n in seen if not n.terminal} == set("FPGB")
    with pytest.raises(ValueError):
        plan.Call("B", 10, 19, 5)


def test_streamed_strips_match_priced_pairs_and_restore_block_order():
    for b, split in ((22, 2), (50, 2), (107, 3), (300, 5), (1000, 6), (96, 16)):
        c = plan.Call("B", b, 4*b, b//2)
        exchange = plan.exchange(c, split)
        for merge in (exchange.active, exchange.ordinary):
            a, n = merge.left, merge.blocks
            bands = merge.bands
            w = len(bands)
            assert merge.slots >= exchange.width
            order = [(i, j) for i in range(n) for j in range(w)]
            counts = Counter()
            for i, x, y in plan.merge_word(merge):
                assert order[i:i+2] == [x, y]
                order[i:i+2] = [y, x]
                low, high = sorted((x[1], y[1]))
                h, _, length, _ = bands[low]
                _, v, _, height = bands[high]
                if h*v:
                    counts[min(merge.cap, length)+min(merge.cap, height)] += h*v
                elif low == high:
                    # Equal extreme keys are a single group exchange, or blank.
                    assert x[0] < a <= y[0]
            assert order == [(i, j) for i in (*range(a, n), *range(a)) for j in range(w)]
            prices = Counter()
            for k, mult in merge.pairs():
                prices[k] += mult
            assert counts == prices
            assert sum(counts.values()) == merge.ribbons
        plain = plan.exchange(c, split, plain_factor=3)
        assert not plain.pieces and plain.ordinary.ribbons == exchange.active.ribbons


def test_virtual_columns_sign_and_length_are_invertible():
    from itertools import product
    lengths = (2, 3, 2, 2, 3)
    for bits in product(range(2), repeat=10):
        hits = (bits[:5], bits[5:])
        active, sign, out = plan.virtual_cut(lengths, hits, 2)
        assert sum(active)+sum(bits) == sum(lengths)
        partners = [[i for i in (2, 3, 4, 0, 1) if line[i]] for line in hits]
        inv = sum(i > j for line in partners for pos, i in enumerate(line) for j in line[pos+1:])
        assert sign == (-1)**inv
        adjoint = plan.virtual_cut(lengths[2:]+lengths[:2], out, 3)
        assert adjoint == (active[2:]+active[:2], sign, hits)
    with pytest.raises(ValueError):
        plan.virtual_cut((0, 1), ((1, 1),), 1)
