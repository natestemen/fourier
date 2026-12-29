from dataclasses import replace
from fractions import Fraction
from itertools import combinations_with_replacement

import pytest

from experiments import qft_grid as packed
from experiments import qft_recursive_cost as cost
from experiments import qft_recursive_plan as plan
from experiments.qft_recursive_grid import grid
from experiments.qft_recursive_sweep import best_outer, outer_bound

POLICY = plan.Policy(3, 2, 23, 50, 51, 1, 2)


def test_direct_merge_on_expanded_words():
    words = [x for n in range(1, 5) for x in combinations_with_replacement(range(3), n)]
    for a in words:
        for b in words:
            for exceptional in ((), (0,), (2,), (0, 2)):
                left = [(x, 0, i) for i, x in enumerate(a)]
                right = [(y, 1, j) for j, y in enumerate(b)]
                order = left+right
                first, second = plan.merge_ladder(a, b, exceptional)
                for i in first:
                    order[i], order[i+1] = order[i+1], order[i]
                assert order == sorted(left+right)
                for k in exceptional:
                    # One virtual exchange, preserving order within each group.
                    start = sum(x < k for x, *_ in order)
                    end = start+sum(x == k for x, *_ in order)
                    order[start:end] = sorted(order[start:end], key=lambda t: -t[1])
                for i in second:
                    order[i], order[i+1] = order[i+1], order[i]
                assert order == right+left


@pytest.mark.parametrize("adjacent", [False, True])
def test_budget_conservation_and_calls(adjacent):
    p = replace(POLICY, adjacent_merges=adjacent)
    nodes = list(plan.tree(100, p))
    unit = cost.allocate(nodes)
    slot_total = sum(times*cost.slots(node) for node, times in nodes[1:])
    assert unit*slot_total+cost.ROOT+cost.GRADIENT == cost.TARGET == Fraction(1, 1000)
    assert packed.EPS/16 == cost.GRADIENT
    row = cost.price(100, p, synthesize=False)
    assert row["tail_units"] == slot_total
    assert row["extremes"] == 8 and row["rectangles"] > 0
    assert row["F_split"] > 1 and row["fourier_chain"] >= 3
    assert (row["ribbons"] == 0) == adjacent
    assert all(row[k] > 0 for k in ("root", "inner_grid", "young", "controls", "ordinary",
                                     "active", "virtual", "index", "induction"))
    total = cost.Fee()
    for i, (node, times) in enumerate(nodes):
        for _, fee in cost.parts(node, unit, False, i == 0):
            total += times*fee
    assert total == cost.Fee(row["toffoli_class"], row["t_budget"],
                             row["two_qubit_budget"], row["gradient_bits"]-2)
    if adjacent:
        assert any(n.switches and n.exchange for n, _ in nodes)
    else:
        assert row["ribbons"] == sum(t*(n.exchange.ordinary.ribbons+2*n.exchange.active.ribbons)
                                     for n, t in nodes if n.exchange)


def test_paper_and_packed_share_tree_and_count_one_gradient():
    a = cost.price(100, POLICY)
    b = cost.price(100, POLICY, synthesize=False)
    c = cost.price(100, POLICY, paper=True, synthesize=False)
    grad = cost.preparation(a["gradient_bits"]-2)
    assert a["toffoli_class"] == b["toffoli_class"] < c["toffoli_class"]
    assert a["t_budget"] == b["t_budget"]+grad.t
    assert a["two_qubit_budget"] == b["two_qubit_budget"]+grad.two
    assert all(a[k] == c[k] for k in ("F_split", "P_split", "G_split", "B_split", "tail_units",
                                       "extremes", "switches", "ribbons", "deletions"))
    with pytest.raises(ValueError):
        cost.price(23, POLICY)


def test_grid_scope_and_odd_split_bound():
    for n, m in [(99, 2), (100, 3), (128, 4), (500, 6)]:
        policy = plan.Policy(m, 2, n-1, n, n, n)
        root = plan.expand(plan.Call("F", n), policy)
        w = plan.ceil_div(n, m)
        assert any(c.op == "P" and c.b == w and c.area >= n+2*w for c, _ in root.children)
        fee, info = grid(n, m, cost.ROOT)
        assert fee.gates == sum(info[key] for key in ("star", "walk", "signed", "positions",
                                  "directory", "transfer", "placements", "adapters", "decoder",
                                  "residual_class"))
        row = cost.price(n, policy, synthesize=False)
        assert row["root"] == fee.gates
        assert row["toffoli_class"] == fee.gates+row["induction"]+row["young"]+row["controls"]
        old = packed.grid_row(n, m, True)
        assert old["walks"] == info["walk"] and old["star"] == info["star"]
        assert fee.gates < old["total_class"]-old["actions"]-sum(old["child_"+key] for key in
                                                                  ("growth", "young", "control"))


def test_outer_pruning_agrees_with_exhaustive_prices():
    n = 85
    rows = [(grid(n, m, cost.ROOT)[0].gates, m) for m in range(2, n+1)]
    assert all(outer_bound(n, m) <= gates for gates, m in rows)
    best = best_outer(n)
    assert (best["root"], best["chunks"]) == min(rows)
