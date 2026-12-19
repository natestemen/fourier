"""Logical resource estimates for direct induction on S_n.

Two schedules share the same precision, rotation policy and exact Toffoli
decomposition. Counted subtotals are specific to those templates. The full
budgets add bookkeeping and workspace allowances. See
docs/qft/compiler/qft-resources.md.
"""
import argparse
import csv
from fractions import Fraction
from itertools import chain
import sys

from .direct_clifford_cost import DEFAULT_EPSILON, _ceil_root, direct_widths
from .direct_kernels import CX_PER_CCX, cordic, rotations
from .direct_overhead import Pair, overhead, stream_extra
from .direct_workspace import workspace


def _budget(space, counted, allowance):
    full = counted + allowance
    return dict(
        qubits_reserved=space.retained, qubits_upper=space.total,
        toffoli_counted=counted.ccx, toffoli_upper=full.ccx,
        cnot_counted=counted.cx + CX_PER_CCX*counted.ccx,
        cnot_upper=full.cx + CX_PER_CCX*full.ccx,
    )


def resource_row(n, epsilon=DEFAULT_EPSILON, *, tables=True):
    """Price retained and streamed schedules, including input and final cleanup."""
    epsilon = Fraction(epsilon)
    p, b = direct_widths(n, epsilon)
    rot = rotations(n, p, b, epsilon, tables=tables)
    rest = overhead(n, p, b, axial=rot.axial_table)
    counted = rest.counted + Pair(rot.cx, rot.ccx)
    retained = workspace(n, p, b, tables=tables)
    streamed = workspace(n, p, b, tables=tables, streamed=True)
    extra = stream_extra(n, b)
    if n > 1:
        # Copy each branch angle to fresh wires before erasing its tape.
        # Repeat the compute/copy/erase to clear the copy after amplification.
        tape = cordic(b+1+_ceil_root(2*n).bit_length(), p)
        extra += 2*rot.branch_words*Pair(tape.cx+p+1, tape.ccx)
    small = _budget(streamed, counted+extra, rest.bookkeeping)
    return dict(n=n, epsilon=str(epsilon), angle_bits=p, weight_bits=b,
                axial_table=int(rot.axial_table),
                **_budget(retained, counted, rest.bookkeeping),
                **{"stream_"+name: count for name, count in small.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int, nargs="*", help="additional degrees")
    parser.add_argument("--through", type=int, default=0, help="include 1 through N")
    parser.add_argument("--epsilon", type=Fraction, default=DEFAULT_EPSILON)
    parser.add_argument("--no-tables", action="store_true",
                        help="disable public lookup of axial rotations")
    args = parser.parse_args()
    if args.through < 0 or not (args.n or args.through) or any(n < 1 for n in args.n):
        parser.error("specify positive degrees or --through N")
    if not 0 < args.epsilon <= Fraction(1, 2):
        parser.error("expected 0 < epsilon <= 1/2")
    degrees = chain(range(1, args.through+1), sorted(n for n in set(args.n) if n > args.through))
    writer = None
    for n in degrees:
        row = resource_row(n, args.epsilon, tables=not args.no_tables)
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=row, lineterminator="\n")
            writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    main()
