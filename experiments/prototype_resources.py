"""Count the unoptimized full_qft_gate_probe circuit by repeated blocks.

The counts are for fixed arithmetic widths. They do not imply any common
QFT error across degrees. See docs/qft/compiler/prototype-resources.md.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from functools import lru_cache
from math import ceil, sqrt
import sys

from direct_induction_gate_bookkeeping import append_cache_xor, append_promise_phase
from direct_induction_gate_probe import (
    append_branching, append_uniform_tag, append_young_generator,
)
from finite_gate_lowering import CCX_WORD
from full_qft_gate_probe import append_outer_boundary
from reversible_gate_ir import Circuit


class _Opcode(str):
    # Adjoint preserves native opcode counts. The allocator only needs
    # operands for reserving wires during a replay that allocates nothing.
    wires = ()

    def inverse(self):
        return self


_OPS = {op: _Opcode(op) for op in ("x", "z", "cx", "ccx", "ry", "cry", "phase")}
_CX_PER_CCX = sum(g.op == "cx" for g in CCX_WORD)


class _Block(Circuit):
    """Run one template with the real allocator and interned opcode tokens."""

    def _emit(self, op, wires=(), angle=None):
        self.gates.append(_OPS[op])

    def append(self, other):
        self.gates.extend(other)

    def array(self, size, width):
        return tuple(self.allocate(width) for _ in range(size))

    def cost(self, start):
        return Counter(self.gates), self.qubit_count - start


@lru_cache(maxsize=None)
def _generator(width, j, angle_bits):
    # Only positions j and j+1 and the tag are read. The public j also
    # determines which constant bits the tag comparator can simplify.
    c = _Block()
    rows, cache = (c.array(j + 2, width) for _ in range(2))
    tag = c.allocate(width)
    start = c.qubit_count
    append_young_generator(c, rows, cache, tag, j, angle_bits=angle_bits)
    return c.cost(start)


def _column(m, fraction_bits, angle_bits):
    width = m.bit_length()
    c = _Block()
    shape, rows = (c.array(m, width) for _ in range(2))
    tag = c.allocate(width)
    start = c.qubit_count
    c.allocate(1)  # attenuation flag
    cache = c.array(m, width)
    fixed = c.qubit_count - start
    append_branching(c, shape, rows[-1], fraction_bits=fraction_bits, angle_bits=angle_bits)
    counts = Counter(c.gates)
    c.gates.clear()
    append_cache_xor(c, rows, cache)
    counts.update(c.gates)
    counts.update(c.gates)
    c.gates.clear()
    # H and its adjoint have the same counts. The attenuation Ry is nonzero.
    append_uniform_tag(c, tag, m)
    counts.update(c.gates)
    counts["ry"] += 1
    peak = c.qubit_count - start
    for j in range(m - 1):
        gates, scratch = _generator(width, j, angle_bits)
        counts.update(gates)
        peak = max(peak, fixed + scratch)
    return counts, peak


def _promise(m, work, kind):
    width = m.bit_length()
    c = _Block()
    shape, rows = (c.array(m, width) for _ in range(2))
    tag = c.allocate(width)
    start = c.qubit_count
    flag, = c.allocate(1)
    append_promise_phase(c, shape, rows, tag, flag, (), kind=kind)
    counts, peak = c.cost(start)
    # Each further tested wire contributes a NOT copy (X, CX), an AND
    # into the running conjunction (CCX), and their inverses. The flag
    # already starts a nonconstant conjunction. All helpers stay live.
    extra = work - 1
    counts.update({op: 2 * extra for op in ("x", "cx", "ccx")})
    return counts, peak + 3 * extra


def _induction(m, fraction_bits, angle_bits):
    column, work = _column(m, fraction_bits, angle_bits)
    source, source_peak = _promise(m, work, "source")
    target, target_peak = _promise(m, work, "target")
    rounds = ceil(sqrt(m))
    pair = source + target + Counter(phase=1)
    counts = Counter({op: (2 * rounds + 1) * column[op] + rounds * pair[op] for op in _OPS})
    return counts, max(source_peak, target_peak)


def _boundary(m, width):
    c = _Block()
    shape, rows = (c.array(m, width) for _ in range(2))
    right = c.allocate(width)
    start = c.qubit_count
    append_outer_boundary(c, shape, rows, right)
    return c.cost(start)


def resource_rows(degrees, fraction_bits=9, angle_bits=9):
    """Return one dict per requested degree, in sorted order without duplicates."""
    degrees = sorted(set(degrees))
    if not degrees or any(type(n) is not int or n < 1 for n in degrees):
        raise ValueError("expected positive integer degrees")
    if not 2 <= fraction_bits <= 24 or not 2 <= angle_bits <= 20:
        raise ValueError("prototype precision outside the supported audit range")

    rows = []
    induction = Counter(x=4)  # S1
    induction_peak = boundary_peak = width = 0
    last = 1
    for n in degrees:
        for m in range(last + 1, n + 1):
            gates, work = _induction(m, fraction_bits, angle_bits)
            induction.update(gates)
            induction_peak = max(induction_peak, work)
        # Earlier boundaries must be rebuilt when the global word width grows.
        if width != n.bit_length():
            width = n.bit_length()
            boundary, boundary_peak = Counter(), 0
            last = 1
        for m in range(last + 1, n + 1):
            gates, work = _boundary(m, width)
            boundary.update(gates)
            boundary_peak = max(boundary_peak, work)
        last = n
        counts = induction + boundary
        data, work = 4 * n * width, max(induction_peak, boundary_peak)
        rotations = counts["ry"] + counts["cry"]
        # Every emitted V,CX,V†,CX word has two CX, regardless of the
        # one-qubit synthesis method. All plain Ry share one fixed control.
        rows.append(dict(
            degree=n, fraction_bits=fraction_bits, angle_bits=angle_bits,
            persistent_data_qubits=data, shared_work_qubits=work,
            logical_qubits=data + work + int(counts["ry"] > 0),
            toffoli=counts["ccx"], cx=counts["cx"], cry=counts["cry"],
            ry=counts["ry"], phase=counts["phase"], x=counts["x"], z=counts["z"],
            finite_cx=counts["cx"] + _CX_PER_CCX * counts["ccx"] + 2 * rotations,
        ))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("degrees", type=int, nargs="+")
    parser.add_argument("--fraction-bits", type=int, default=9)
    parser.add_argument("--angle-bits", type=int, default=9)
    args = parser.parse_args()
    rows = resource_rows(args.degrees, args.fraction_bits, args.angle_bits)
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
