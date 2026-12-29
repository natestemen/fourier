"""Integer boundary and multiplicity checks for the manuscript's call graph."""
from collections import Counter

from experiments.qft_qualtran.paper_plan import PROOF_M as M, Call, call_bits, expand, plan


def test_fourier_floor_and_ranked_widths():
    assert expand(Call("F", M-1), M) == ((), 0, 0, None)
    b = 3*M+1
    edges, switches, blocks, ex = expand(Call("F", b), M)
    assert (switches, blocks, ex) == (0, M+1, None)
    # w=3 has two ranks, including the capacity-one band.
    assert dict(edges) == {Call("F", 3): 12*blocks, Call("F", 1): 4*blocks,
                           Call("P", 3, 2*b): 8*blocks, Call("P", 1, 2*b): 4*blocks,
                           Call("P", b, 2*b): 2}
    assert plan(M-1)[2] == 1
    assert plan(M)[2] == 2
    assert plan(M*M)[2] == 3


def test_benes_and_gathers():
    edges, switches, _, _ = expand(Call("P", 15, 30), 4)
    assert switches == 14
    assert dict(edges) == {Call("P", 7, 30): 1, Call("P", 8, 30): 1, Call("G", 15, 30): 2}
    assert dict(expand(Call("G", 15, 30), 4)[0]) == {
        Call("G", 6, 30): 1, Call("G", 9, 30): 1, Call("B", 8, 30, 3): 1}
    assert expand(Call("B", 8, 256, 4), 4) == ((), 16, 0, None)
    assert expand(Call("B", 8, 255, 4), 4)[0]


def test_exceptional_ties():
    b, n = 2**149, 2**151
    edges, _, blocks, ex = expand(Call("B", b, n, b//2), M)
    w = b//M
    assert len(ex.pieces) == 2
    assert ex.rectangles == 2*ex.ell*sum(ex.pieces)
    assert (ex.z-1)**10 < n**3*b**2 <= ex.z**10
    assert (ex.ell-1)**10 < n*b**4 <= ex.ell**10
    middle = sum(max(1 << j, w >> j) < ex.z for j in range(w.bit_length()))
    assert ex.middle == middle
    expected = Counter({w: 3*4*blocks})
    for length in (middle, w.bit_length(), w.bit_length()):
        for i in range(1, length+1):
            expected[w//i] += 2*(3*blocks-4)
    assert dict(edges) == {c: count for width, count in expected.items()
                           for c in (Call("F", width), Call("P", width, n))}


def test_dag_and_error_reserve():
    for n, m in [(63, 8), (10000, 256), (M, M), (17*M+1, M)]:
        order, counts, _ = plan(n, m)
        assert order[-1] == Call("F", n)
        seen = set()
        demand = Counter({order[-1]: 1})
        for c in order:
            for child, copies in expand(c, m)[0]:
                assert child in seen and copies >= 1
                demand[child] += counts[c]*copies
            seen.add(c)
        assert counts == demand
        calls = sum(counts.values())
        bits = call_bits(n, calls, m)
        assert 2*calls*1000 <= 1 << bits
        if m == M:
            assert 2**(2*(bits-26)) < n**3 <= 2**(2*(bits-25))
