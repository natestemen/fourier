"""Logical CX, CCX and scratch from the actual direct rotation templates."""
from dataclasses import dataclass
from functools import lru_cache

from .axial_lookup import generator, read_cost
from .direct_clifford_cost import (
    DEFAULT_EPSILON, _blocks, _ceil_root, angle_tape, gradient_counts, kickback_counts,
)
from .finite_gate_lowering import CCX_WORD
from .normalized_angles import _guard

CX_PER_CCX = sum(g.op == "cx" for g in CCX_WORD)


@lru_cache(maxsize=512)
def cordic(width, bits, unit=False):
    """The forward tape chosen by best_rotation with ordinary Toffolis."""
    old = angle_tape(width, bits, unit)
    if (width+1)//2 > _guard(bits)+1:
        return old
    new = angle_tape(width, bits, unit, True)
    return min(old, new, key=lambda tape: tape.cost.total)


@dataclass(frozen=True)
class Rotations:
    cx: int
    ccx: int
    axial_table: bool
    young_calls: int
    branch_words: int
    kickbacks: int


def rotations(n, angle_bits, weight_bits, epsilon=DEFAULT_EPSILON, *, tables=True):
    """One shared gradient. Retain branching words across all amplification calls."""
    if any(type(x) is not int or x < 1 for x in (n, angle_bits, weight_bits)):
        raise ValueError("degree and precisions must be positive integers")
    if n == 1:
        return Rotations(0, 0, False, 0, 0, 0)
    s, p = n.bit_length()+2, angle_bits
    mass = weight_bits+1+_ceil_root(2*n).bit_length()
    table = generator(n, s, p, tables=tables).table
    young = read_cost(n, p) if table else cordic(2*s, p, unit=True)
    branch = cordic(mass, p)
    calls = words = kicks = 0
    for first, last, r, k, d, _ in _blocks(n):
        levels = last-first+1
        columns = (2*r+1)*levels
        calls += columns*(first+last-2)//2
        words += levels*(k-1)
        kicks += columns*(k-1+d)
    kicks += calls
    _, add_cx, add_ccx = kickback_counts(p)
    _, prep_cx = gradient_counts(p, epsilon)
    cx = prep_cx + kicks*add_cx + 2*(calls*young.cx + words*branch.cx)
    ccx = kicks*add_ccx + 2*(calls*young.ccx + words*branch.ccx)
    return Rotations(cx, ccx, table, calls, words, kicks)
