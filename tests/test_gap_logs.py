"""Cross-check geometry, finite words and actual X/CX/CCX table circuits."""
from decimal import Decimal, localcontext
from math import isqrt, prod

import pytest

from experiments.fast_log_masses import _log_entry
from experiments.gap_logs import gap_bound, logs, build, lookup, plan, read_log
from experiments.open_cell_cost import events, toggles
from experiments.reversible_gate_ir import Circuit, basis_index, word_value
from experiments.shared_lookup_cost import GateCount


def _parts(total, cap):
    if not total:
        yield ()
    for i in range(1, min(total, cap)+1):
        for tail in _parts(total-i, i):
            yield (i,)+tail


def test_joint_gap_bound_for_all_small_open_cells():
    n = 13
    parts = [p for size in range(n+1) for p in _parts(size, size)]
    words = {p: toggles(p, n) for p in parts}
    seen = 0
    for shape in parts:
        s = shape+(0,)*(n+1-len(shape))
        for other in parts:
            r = other+(0,)*(n-len(other))
            if not all(s[i]+1 >= r[i] >= s[i+1] for i in range(n)):
                continue
            seq = sorted(t.site for t in events(words[other], words[shape])
                         if t.free(True) or t.free(False))
            for i, value in enumerate(seq):
                for j in range(i):
                    assert value-seq[j] <= gap_bound(n, j, len(seq)-1-i)
            seen += 1
    assert seen > 1000


@pytest.mark.parametrize("bound", [2, 7, 34, 85, 141, 256, 591])
@pytest.mark.parametrize("relative", [True, False])
def test_grouped_constant_table_and_gray_walk(bound, relative):
    c = Circuit()
    addr = c.allocate(bound.bit_length())
    width, frac = 19, 13
    negative = bool(bound % 2)
    out = read_log(c, addr, bound, frac, width, negative, relative)
    cfg = lookup(bound, width, relative)
    assert c.qubit_count == len(addr)+cfg.space
    assert c.gate_counts['cx'] <= cfg.gates.cx
    assert c.gate_counts['x'] == cfg.gates.x
    assert c.gate_counts['ccx'] == cfg.gates.ccx
    adj = c.inverse()
    for i in sorted({0, 1, bound, bound-1, *range(0, bound, 1+bound//16)}):
        result, phase = c.simulate_basis(i)
        v = (-1 if negative else 1)*_log_entry(i, frac)
        assert word_value(result, out) == v % (1 << width)
        assert phase == 1 and adj.simulate_basis(result) == (i, 1)


@pytest.mark.parametrize("n,k", [(1, 1), (5, 3), (9, 4)])
def test_complete_table_price_active_suffix_and_erasure(n, k):
    b, d = 7, (2*n).bit_length()
    c = Circuit()
    xy = [c.allocate(d) for _ in range(2*k-1)]
    count = c.allocate(k.bit_length())
    initial = c.qubit_count
    data = build(c, n, k, d, b, xy[:k], xy[k:], count)
    compiled = plan(n, k, d, b)
    assert c.qubit_count-initial <= compiled.space
    true = 2*GateCount(**c.gate_counts)
    assert true.total <= compiled.total
    assert true.ccx == compiled.gates.ccx
    back = c.inverse()
    for a in range(k+1):
        x = [n+2*i-(a-1) for i in range(a)]+[2*n]*(k-a)
        y = [n+2*i-(a-2) for i in range(a-1)]+[1]*(k-max(a, 1))
        expected = logs(n, k, d, b, x, y, a)
        start = basis_index(list(zip(xy, x+y))+[(count, a)])
        result, phase = c.simulate_basis(start)
        assert phase == 1
        assert all(word_value(result, w) == v % (1 << len(w))
                   for w, v in zip(data, expected, strict=True))
        assert back.simulate_basis(result) == (start, 1)


def test_full_width_staircase_against_exact_residue_products():
    n, d, b = 9999, 15, 61
    k = 1+(isqrt(1+8*n)-1)//2
    shape = [1999]+list(range(119, 0, -1))+[1]*860
    assert sum(shape) == n
    x = [n+a-j for j, a in enumerate(shape+[0]) if j == 0 or a < shape[j-1]][::-1]
    y = [n+a-1-j for j, a in enumerate(shape) if j == len(shape)-1 or a > shape[j+1]][::-1]
    actual = logs(n, k, d, b, x+[0]*(k-len(x)), y+[0]*(k-1-len(y)), len(x))
    with localcontext() as ctx:
        ctx.prec = 90
        two = Decimal(2).ln()
        for own, other, result in ((x,y,actual[:k]), (y,x,actual[k:])):
            assert not any(result[len(own):])
            for i, z in enumerate(own):
                num = prod(abs(z-a) for a in other)
                den = prod(abs(z-a) for a in own if a != z)
                exact = (Decimal(num)/den).ln()/two
                assert abs(exact*(1 << b) - result[i]) < 1
