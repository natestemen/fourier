"""Gate-level checks of phase loading and all erasure branches on small tables."""
from math import asin, pi
from random import Random

import pytest

from experiments import qft_phase_lookup as lut
from experiments.reversible_gate_ir import Circuit, apply_gates, word_value


def _check(words, width, cut, axial=False):
    bound = len(words)-1
    d = bound.bit_length()
    c = Circuit()
    addr, out, copy = c.allocate(d), c.allocate(width), c.allocate(width)
    read = lut.emit(c, addr, out, words, cut)
    budget = lut.split_price(bound, width, cut, axial)
    assert sum(c.gate_counts.get(g, 0) for g in ("t", "tdg")) <= budget.rotations
    assert c.gate_counts.get("ccx", 0) <= budget.ands
    for x, y in zip(out, copy, strict=True):
        c.cx(x, y)
    # Include all physical addresses, using the actual returned value on
    # unpromised ones. The lookup must not introduce a relative phase.
    state = c.simulate({i: 1+0.5j*i for i in range(1 << d)}, cutoff=1e-10)
    assert len(state) == 1 << d
    expected = {}
    for index in state:
        i, result = word_value(index, addr), word_value(index, out)
        if i <= bound:
            assert result == words[i]
        expected[i | result << (d+width)] = 1+0.5j*i
    begin = len(c.gates)
    for m in range(1 << width):
        if m:
            # Rebuild the tape as each erasure consumes it.
            c = Circuit()
            addr, out, copy = c.allocate(d), c.allocate(width), c.allocate(width)
            read = lut.emit(c, addr, out, words, cut)
            begin = len(c.gates)
        read.correct(m)
        branch = {idx ^ (word_value(idx, out) << d):
                  amp*(-1)**(m & word_value(idx, out)).bit_count()
                  for idx, amp in state.items()}
        result = apply_gates(c.gates[begin:], branch, cutoff=1e-10)
        assert result.keys() == expected.keys()
        assert all(abs(z-result[i]) < 1e-10 for i, z in expected.items())


@pytest.mark.parametrize("bound", [2, 3, 4, 5, 6, 7, 12, 13, 17, 22])
def test_superposition(bound):
    rng = Random(bound)
    for cut in range(1, bound.bit_length()):
        words = [rng.randrange(8) for _ in range(bound+1)]
        _check(words, 3, cut)


def test_axial_price():
    for bits in (4, 9, 50):
        for bound in (100, 255, 721, 1204):
            p = lut.price(bound, bits, axial=True)
            c = Circuit()
            words = [0]+[round((1 << bits)*asin(1/i)/(2*pi)) for i in range(1, bound+1)]
            lut.emit(c, c.allocate(bound.bit_length()), c.allocate(bits), words, p.cut)
            assert sum(c.gate_counts.get(g, 0) for g in ("t", "tdg")) <= p.rotations
            assert c.gate_counts.get("ccx", 0) <= p.ands


def test_angles_and_signed_words():
    bound = 12
    turns = [0]+[round(32*asin(1/i)/(2*pi)) for i in range(1, bound+1)]
    _check(turns, 5, 2, True)
    from experiments.fast_log_masses import _log_entry
    for sign in (1, -1):
        words = [(sign*_log_entry(i, 2)) % 32 for i in range(bound+1)]
        _check(words, 5, 2)


def test_archived_finite_counts():
    import csv
    from experiments import qft_base as base, qft_corner_shift

    def rows(path):
        with (base.DATA.parent/path).open() as handle:
            return {int(r["n"]): r for r in csv.DictReader(handle)}

    old = rows("qft_optimized/interface.csv")
    grid = rows("qft_wide/gates.csv")
    new = rows("qft_phase/comparison.csv")
    assert tuple(new) == base.SIZES
    for n, record in new.items():
        row = {k: int(v) for k, v in record.items() if k != "reduction"}
        assert row["prior_native"] == int(old[n]["native_class"])
        assert row["prior_rows"] == int(old[n]["total_class"])
        assert row["prior_grid"] == int(grid[n]["total"])
        assert row["m"] == int(grid[n]["m"])
        assert row["corners_saved"] == int(old[n]["shape_budget"])-qft_corner_shift.cost(n)
        delta = row["read_saved"]+row["retained_saved"]
        assert row["native"]+delta == row["prior_native"]
        assert row["rows"]+delta+row["corners_saved"] == row["prior_rows"]
        assert row["grid"]+row["star_saved"]+row["descendants_saved"] == row["prior_grid"]
        assert 0 < row["star_saved"] < int(grid[n]["star"])
        assert 0 < row["grid_retained_saved"] < row["descendants_saved"] < int(grid[n]["non_grid"])
        assert row["prior_best"] == min(row["prior_rows"], row["prior_cap"], row["prior_grid"])
        assert row["best"] == min(row["rows"], row["cap"], row["grid"])
        assert row["without_retention"] == min(row["rows"]+row["retained_saved"],
                                              row["cap"]+row["cap_retained_saved"],
                                              row["grid"]+row["grid_retained_saved"])
        assert 0 < row["best"] < row["without_retention"] < row["prior_best"]
        assert 1-row["best"]/row["prior_best"] == float(record["reduction"])
