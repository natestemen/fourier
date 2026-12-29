"""Reprice RRZ v1.0.0 from its actual Qualtran call graph.

Use the separate environment described in data/qft_optimized/README.md.
Only this module needs snqft. Never modify the upstream package or its registry.
"""
import argparse
import csv
import json
from functools import lru_cache
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path

import attrs
import numpy as np
from qualtran import QAny, QFxp
from qualtran.bloqs.basic_gates import CNOT, Hadamard, SGate
from qualtran.bloqs.bookkeeping import Cast, Join, Split
from qualtran.bloqs.rotations import AddIntoPhaseGrad
from qualtran.resource_counting import QECGatesCost, QubitCount, get_cost_value
from snqft import Params, QFTSymmetricGroup, costs, verify
from snqft.angle_hybrid import Hybrid
from snqft.grow import GrowWidths, grow_slots
from snqft.rest import GrowSlot
from snqft.transform import LadderStep, Level, LevelRangePart
from snqft.young_rotation import SignedPhaseRotation

from .qft_base import DATA, EPSILON, SIZES, input_ands, schedule


@lru_cache(maxsize=256)
def gates(bloq):
    return get_cost_value(bloq, QECGatesCost())


def extra(bloq):
    """Peak wires beyond THRU and LEFT inputs, including fresh results."""
    return int(get_cost_value(bloq, QubitCount())) - sum(r.total_bits() for r in bloq.signature.lefts())


def pair(bloq):
    return gates(bloq) + gates(bloq.adjoint())


def price(gc):
    return int(costs.toffoli_class(gc))


@attrs.frozen
class ComplementedKick(SignedPhaseRotation):
    """Conjugate a translation by y -> -1-y, conditional on the Y eigenbit."""

    def build_composite_bloq(self, bb, ctrl, target, angle, phase_grad):
        b = self.b
        fx = QFxp(b, b)

        def complement(eigenbit, reg):
            wires = bb.add(Split(fx), reg=reg)
            for i, bit in enumerate(wires):
                eigenbit, wires[i] = bb.add(CNOT(), ctrl=eigenbit, target=bit)
            return eigenbit, bb.add(Join(fx), reg=wires)

        target = bb.add(SGate().adjoint(), q=target)
        target = bb.add(Hadamard(), q=target)
        angle = bb.add(Cast(QAny(b), fx), reg=angle)
        target, phase_grad = complement(target, phase_grad)
        ctrl, angle, phase_grad = bb.add(
            AddIntoPhaseGrad(b, b, controlled_by=1, sign=self.sign),
            ctrl=ctrl, x=angle, phase_grad=phase_grad)
        target, phase_grad = complement(target, phase_grad)
        angle = bb.add(Cast(fx, QAny(b)), reg=angle)
        target = bb.add(Hadamard(), q=target)
        target = bb.add(SGate(), q=target)
        return dict(ctrl=ctrl, target=target, angle=angle, phase_grad=phase_grad)


def kick_delta(b, sign):
    old, new = SignedPhaseRotation(b, sign), ComplementedKick(b, sign)
    delta = gates(new) + (-1)*gates(old)
    assert delta.and_bloq == 2-2*b
    assert delta == gates(new.adjoint()) + (-1)*gates(old.adjoint())
    return delta


def check_kicks():
    for sign in (-1, 1):
        for b in (2, 3):
            np.testing.assert_allclose(ComplementedKick(b, sign).tensor_contract(),
                                       SignedPhaseRotation(b, sign).tensor_contract(),
                                       atol=1e-12)


def choices(d, b):
    """All candidates address exactly d bits, irrespective of the gap in superposition."""
    for k in range(4, min(13, d)+1):
        angle = Hybrid(k).bloq(d, b)
        count = pair(angle)
        yield price(count), k, count, angle


def audit(d, b, k, checked_tables):
    """Execute the upstream forward and inverse gates on every d-bit input."""
    variant = Hybrid(k)
    if (k, b) not in checked_tables:
        # Reassemble every public word from the counted QROAM data. Simulate
        # the library lookup and measurement inverse at boundary cases below.
        lookup = variant.bloq(d, b).lookup.lookup
        table = variant.table(d, b)
        assert len(table) == 1 << k and sum(lookup.target_bitsizes) == b
        for r, value in enumerate(table):
            got = 0
            for size, chunk in zip(reversed(lookup.target_bitsizes), reversed(lookup.data), strict=True):
                got = (got << size) | int(chunk[r])
            if got != value or (r and abs(verify.angle_reference_error(r, got, b)) > .5):
                raise ArithmeticError((d, b, k, r, "lookup"))
        checked_tables.add((k, b))
    program = variant.program(d, b)
    if program and verify.gate_list_errors(program):
        raise ArithmeticError("invalid gate list")
    errors = ("model_out_of_range", "circuit_mismatches", "scratch_not_returned",
              "inputs_changed", "input_overflow", "table_input_mismatches")
    worst = 0.
    for start in range(0, 1 << d, verify.CHUNK):
        r = verify.angle_chunk((variant, d, b, start, min(1 << d, verify.CHUNK)))
        worst = max(worst, r["worst_abs"])
        if any(r[key] for key in errors) or worst > 0.51 or r["model_at_zero"] not in (None, 0):
            raise ArithmeticError(r)
    if verify.check_bloq(variant, d, b, sorted({0, 1, (1 << k)-1, (1 << k) % (1 << d), (1 << d)-1})):
        raise ArithmeticError((d, b, k, "angle bloq"))
    return worst


def estimate(n, eps, *, check=False):
    p = Params.build(n, float(eps))
    b = p.b
    s = schedule(n)
    baseline = costs.estimate(n, float(eps))
    original = gates(QFTSymmetricGroup(p))
    assert price(original) == baseline["toffoli_class"]
    assert (s.young, s.attempts, s.young+s.slots) == (
        baseline["N_rot"], baseline["attempts"], baseline["computed_angle_rotations"])
    # Rebuild the whole growth part with g bits. The remaining b-g low
    # gradient bits are spectators. No preparation/unpreparation per level.
    g = s.grow_bits(b, eps)
    widths = GrowWidths.of(n, g, p.w)
    small = attrs.evolve(p, b=g, F=widths.F, fs=widths.fs, fz=widths.fz)

    def growth(q):
        slot = gates(GrowSlot(q))
        assert price(slot) == price(gates(GrowSlot(q).adjoint()))
        return gates(LevelRangePart(q, 2, n, "growth_angles")) + s.slots*slot

    young = gates(LadderStep(p))
    assert price(young) == price(gates(LadderStep(p).adjoint())) == baseline["C_rot"]
    old_angle = pair(Hybrid().bloq(p.w, b))
    common = young + (-1)*old_angle + kick_delta(b, 1)
    keep = original + (-s.young)*young + (-1)*growth(p)
    grow = growth(small) + s.slots*kick_delta(g, -1)
    new = keep + grow
    rows = []
    lookup_peak = 0
    checked_tables = set()
    for d, calls in s.widths:
        _, k, angle, bloq = min(choices(d, b))
        step = common + angle
        new += calls*step
        scratch = max(extra(bloq), extra(bloq.adjoint()) + bloq.signature.n_qubits()-d)
        lookup_peak = max(lookup_peak, scratch)
        row = dict(n=n, b=b, gap_bits=d, table_bits=k, calls=calls,
                   angle_class=price(angle), step_class=price(step), angle_scratch=scratch)
        if check:
            row.update(register_inputs=1 << d, max_error_ulp=audit(d, b, k, checked_tables))
        rows.append(row)

    # Reserve the whole old ladder scratch in addition to the new angle,
    # and the larger gradient even during the g-bit growth arithmetic.
    data = QFTSymmetricGroup(p).signature.n_qubits()
    held = data+b+1+p.w+grow_slots(n)*(g+widths.word)
    peak = max(int(get_cost_value(Level(small, n), QubitCount()))+b-g,
               held+extra(LadderStep(p))+lookup_peak, data+4*p.w)
    assert new.rotation == original.rotation and new.t % 4 == original.t % 4
    assert all(x >= 0 for x in (new.and_bloq, new.t, new.toffoli, new.cswap))
    total = price(new)
    assert total == (sum(r["calls"]*r["step_class"] for r in rows) + price(grow) + price(keep))
    # T projection excludes the separately budgeted fixed-angle rotations.
    # Two-qubit subtotal counts only the indicated primitive decompositions.
    t = new.t + 4*new.and_bloq + 7*(new.toffoli + new.cswap)
    entanglers = 4*new.and_bloq + 6*new.toffoli + 8*new.cswap
    return dict(n=n, operator_error=float(eps), b=b, grow_bits=g, attempts=s.attempts,
                young_calls=s.young, grow_slots=s.slots, grow_norm_units=s.grow_norm,
                angle_error_bound=float(s.error(b, g)), rrz_class=price(original),
                rrz_qubits=baseline["qubits"], rrz_step=price(young),
                young_class=total-price(keep)-price(grow), growth_class=price(grow),
                other_class=price(keep), toffoli_class=total, over_rrz=total/price(original),
                input_ands=input_ands(n), with_one_line=total+input_ands(n),
                ccx=int(new.toffoli), ands=int(new.and_bloq), cswaps=int(new.cswap),
                raw_t=int(new.t), t_before_fixed=int(t), two_qubit_subtotal=int(entanglers),
                fixed_rotations=int(new.rotation), fixed_tolerance=baseline["fixed_rotation_tolerance"],
                peak_qubits=peak), rows


def save(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(output, check=False):
    if version("snqft-resources") != "1.0.0" or version("qualtran") != "0.7.0":
        raise RuntimeError("use RRZ v1.0.0 and its locked dependencies")
    paper = json.loads(files("snqft").joinpath("data/paper-v1.json").read_text())
    if check:
        check_kicks()
    totals, ladders = [], []
    for n in SIZES:
        row, steps = estimate(n, EPSILON, check=check)
        old = next(r for r in paper["rows"] if r["n"] == n and r["eps"] == float(EPSILON)
                   and r["angle"] == "hybrid")
        for key, src in (("rrz_class", "toffoli_class"), ("rrz_qubits", "qubits"),
                         ("rrz_step", "C_rot"), ("fixed_rotations", "fixed_rotations")):
            assert row[key] == old[src], (n, key, row[key], old[src])
        print(n, row["toffoli_class"], row["over_rrz"], row["peak_qubits"], flush=True)
        totals.append(row)
        ladders.extend(steps)
    output.mkdir(parents=True, exist_ok=True)
    save(output/"base.csv", totals)
    save(output/("verified_ladders.csv" if check else "ladders.csv"), ladders)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DATA)
    parser.add_argument("--check", action="store_true", help="exhaustive finite gate-list and angle checks")
    args = parser.parse_args()
    run(args.output_dir, args.check)
