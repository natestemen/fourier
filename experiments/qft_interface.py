"""Explicit corner-list and row-word conversions for finite induction.

The registers here contain the two successive contents, including a right
content history in place of the compressed corner ranks. Zero is blank.
"""
import csv
from math import isqrt
from pathlib import Path

from .qft_base import DATA
from .reversible_gate_ir import BooleanBuilder, inverse_gates


def costs(v):
    w, k = (2*v).bit_length(), (isqrt(8*v+1)+1)//2
    return 128*w*v*(k+4)**2, 100*w*v*v+40*w*v


def _inc(b, value, flag):
    result = []
    for x in value:
        result.append(b.bxor(x, flag))
        flag = b.band(x, flag)
    return tuple(result)


def _scatter(circuit, candidates, output):
    """Rank each survivor separately, so no quadratic rank scratch is needed."""
    for live, value in candidates:
        b = BooleanBuilder(circuit)
        w = len(value)
        rank = b.const(0, w)
        for valid, other in candidates:
            before = b.band(valid, b.ult(other, value))
            rank = _inc(b, rank, before)
        for j, (flag, word) in enumerate(output):
            selected = b.band(live, b.eq(rank, b.const(j, w)))
            circuit.xor_into(selected, flag)
            for x, target in zip(value, word, strict=True):
                circuit.xor_into(b.band(selected, x), target)
        b.uncompute()


def _write(circuit, x, y, c, enable, new_x, new_y):
    """XOR the result of adding c into separate output registers."""
    b = BooleanBuilder(circuit)
    w = len(c)
    neighbors = b.sub(c, b.const(1, w)), _inc(b, c, 1)
    keep = [(b.band(live, b.bnot(b.band(enable, b.eq(val, c)))), val)
            for live, val in x]
    matches = [[b.band(live, b.eq(val, z)) for live, val in y] for z in neighbors]
    for z, flags in zip(neighbors, matches, strict=True):
        keep.append((b.band(enable, b.bnot(b.any_bits(flags))), z))
    rest = []
    for i, (live, val) in enumerate(y):
        cancel = b.band(enable, b.bor(matches[0][i], matches[1][i]))
        rest.append((b.band(live, b.bnot(cancel)), val))
    rest.append((enable, c))
    _scatter(circuit, keep, new_x)
    _scatter(circuit, rest, new_y)
    b.uncompute()


def update(circuit, x, y, c, enable, new_x, new_y):
    """Add one box, then erase the inputs by the dual removable-box rule."""
    _write(circuit, x, y, c, enable, new_x, new_y)
    _write(circuit, new_y, new_x, c, enable, y, x)


def _count_match(circuit, prev, value, word, mask=False):
    """Increment one output on equality, using a single reusable carry chain."""
    b = BooleanBuilder(circuit)
    hit = b.eq(prev, value)
    if mask:
        hit = b.band(hit, b.any_bits(value))
    carry = circuit.allocate(len(word))
    circuit.xor_into(hit, carry[0])
    for i, bit in enumerate(word[:-1]):
        circuit.ccx(carry[i], bit, carry[i+1])
    for i in reversed(range(len(word))):
        circuit.cx(carry[i], word[i])
        if i:
            circuit.ccx(carry[i-1], word[i-1], carry[i])
    circuit.xor_into(hit, carry[0])
    circuit.release(carry)
    b.uncompute()


def _copy_tableau(circuit, src, dst, v, to_rows):
    for i, (value, output) in enumerate(zip(src, dst, strict=True)):
        b = BooleanBuilder(circuit)
        w = len(value)
        live = b.any_bits(value)
        shift = b.sub(b.const(v, w), value)
        if to_rows:
            shift = b.mux(b.ult(value, b.const(v, w)), shift, b.const(0, w))
        b.copy_then_uncompute(tuple(b.band(live, bit) for bit in shift), output)
        for prev in src[:i+1]:
            _count_match(circuit, prev, value, output, mask=True)


def convert(circuit, contents, rows, lengths=None):
    """Take offset contents to rows in place, optionally writing a partition."""
    v = len(rows)
    _copy_tableau(circuit, contents, rows, v, True)
    # Erasure uses the inverse of the write. In-place increments are
    # additions, so a second forward write would not XOR out the data.
    start = len(circuit.gates)
    _copy_tableau(circuit, rows, contents, v, False)
    circuit.gates[start:] = inverse_gates(circuit.gates[start:])
    if lengths is not None:
        for j, length in enumerate(lengths, 1):
            for value in rows:
                _count_match(circuit, value, BooleanBuilder.const(j, len(length)), length)


def comparison(path=DATA/"base.csv"):
    """RRZ-derived induction with the same external registers as the grid."""
    with Path(path).open(newline="") as handle:
        for row in csv.DictReader(handle):
            n = int(row["n"])
            w, k = (2*n).bit_length(), (isqrt(8*n+1)+1)//2
            corners, rows = costs(n)
            # Charge even the now redundant shape-update model within base.
            extra = int(row["input_ands"])+corners+rows
            total = int(row["toffoli_class"])+extra
            # Reserve the additional content history, both output tableaux
            # and the partition. A streamed rank or a row count can use the
            # same scratch. Keep the original compressed storage in reserve.
            workspace = 4*n*w+256*(k+4)*(w+1)
            rrz = int(row["rrz_class"])
            yield dict(n=n, rrz_class=rrz, native_class=int(row["toffoli_class"]),
                       input_ands=row["input_ands"], shape_budget=corners, row_budget=rows,
                       total_class=total, over_rrz=total/rrz,
                       t_before_fixed_budget=int(row["t_before_fixed"])+7*extra,
                       fixed_rotations=row["fixed_rotations"], extra_two_qubit_budget=32*extra,
                       qubit_allowance=int(row["peak_qubits"])+workspace)


if __name__ == "__main__":
    import sys
    rows = list(comparison())
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
