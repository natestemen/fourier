"""Logical qubit budget for the normalized direct-induction gate schedule.

By default the angle and weight tapes survive an entire level. Streaming
keeps only their outputs. See docs/qft/compiler/direct-workspace.md.
"""

from dataclasses import dataclass

from . import normalized_masses as nm
from .axial_lookup import generator
from .direct_clifford_cost import _ceil_root, _pow2
from .direct_kernels import cordic
from .gap_logs import lookup
from .reversible_gate_ir import BooleanBuilder


def emit_factor(c, value, corner, other, removable, flags, *, left):
    """One forward bounded-product update. Keep the tape until reversal.

    Each content and each activity flag has its own register. The initial
    value can use the first activity flag as its high bit.
    For j<i (left), compute (y_j-x_i)/(x_j-x_i). Otherwise compute
    (x_i-y_j)/(x_i-x_{j+1}). A disabled factor is one.
    """
    def distance(z):
        a, d = (z, corner) if left else (corner, z)
        return nm._sub(c, a, d)[0]

    s = len(corner)
    a, d = distance(removable), distance(other)
    builder = BooleanBuilder(c)
    enabled = builder.all_bits((*flags, builder.any_bits(d)))
    one = nm._constant(c, 1, s)
    a = nm._mux(c, enabled, a, one)
    d = nm._mux(c, enabled, d, one)

    product = nm._multiply(c, value, a)
    divisor = d + c.allocate(2)
    remainder = c.allocate(s + 1)
    quotient = []
    for bit in reversed(product):
        trial = (bit,) + remainder
        diff, enough = nm._sub(c, trial, divisor)
        remainder = nm._mux(c, enough, diff, trial)[:-1]
        quotient.append(enough)
    # The no-borrow carries are the quotient bits. On promised inputs
    # the quotient fits because a <= d, including the disabled case.
    return tuple(reversed(quotient))[:len(value)]


def _factor_space(s, b):
    """Fresh wires in emit_factor, including the returned quotient."""
    # Two differences, denominator OR, enable AND, one and two muxes.
    setup = 2*(3*s+1) + (s-1) + 3 + s + 2*s
    # Two high zeros on the divisor, initial remainder, trial and mux.
    division = 2 + (s+1) + (b+1+s)*(4*(s+2)+1)
    return setup + nm._mul_space(b+1, s) + division


@dataclass(frozen=True)
class DirectWorkspace:
    registers: int
    local: int = 0
    gradient: int = 0
    corners: int = 0
    weight_tape: int = 0
    mass_tree: int = 0
    angle_tape: int = 0
    leaf_scratch: int = 0
    angle_scratch: int = 0
    column: int = 0
    final_cleanup: int = 0

    @property
    def conversion(self):
        return self.local

    @property
    def shared(self):
        return (self.gradient + self.corners + self.weight_tape
                + self.mass_tree + self.angle_tape)

    @property
    def induction(self):
        return self.shared + max(self.leaf_scratch, self.angle_scratch, self.column)

    @property
    def retained(self):
        """Simultaneous allocations in the largest last-level kernel.

        Only counts this layout, excluding the conservative local allowance
        (also used for conversion). No lower bound on other QFT circuits.
        """
        return self.registers + self.shared + max(
            self.leaf_scratch, self.angle_scratch, self.column - self.local)

    @property
    def total(self):
        return self.registers + max(self.conversion, self.induction, self.final_cleanup)


def workspace(n, angle_bits, weight_bits, *, tables=True, streamed=False):
    """Upper budget for one QFT including input, output and all ancillas.

    Use the precisions of direct_cost(n, epsilon, normalize=True). Assumes
    exact CCX and the generator policy of axial_lookup.reprice. Streaming
    copies each leaf and angle, then erases and later recomputes its tape.
    """
    if any(type(v) is not int or v < 1 for v in (n, angle_bits, weight_bits)):
        raise ValueError("degree and precisions must be positive integers")
    s = n.bit_length() + 2
    if n == 1:
        return DirectWorkspace(3*s)
    p, b = angle_bits, weight_bits
    t = _ceil_root(2*n).bit_length()
    k, u = 1 << t, b + 1 + t
    records = _pow2(2*n)
    depth = records.bit_length() - 1
    swaps = records * depth * (depth+1) // 4

    # Keep both sorted lists and both decision strings until reversal.
    corners = 2*(records*(3*s+1) + swaps)
    # The leaf starts as the activity bit followed by b fractional zeros.
    # The last (b+1)-bit quotient aliases the final division carries.
    leaf = (k-1)*_factor_space(s, b)
    weights = k*b + k*(b+1 if streamed else leaf)
    # Zero padding, fresh sums with carries and two input copies per angle.
    masses = k*t + (k-1)*(2*u+1 + 2*u)
    angle = cordic(u, p).scratch
    angles = (k-1)*(p+1 if streamed else angle)

    # All rotations in a column are sequential. One extra tape suffices.
    if generator(n, s, p, tables=tables).table:
        axial = lookup(n-1, p+1).space
    else:
        axial = s + nm._mul_space(s, s) + cordic(2*s, p, unit=True).scratch
    local = 64*s + 32
    column = (s+t+1) + local + axial + (p+3)

    # One tableau at a time. Two sorts on the same rank-bearing records.
    cleanup = records*(3*s+1) + 2*swaps + local
    return DirectWorkspace(
        registers=5*n*s, local=local, gradient=p+2, corners=corners,
        weight_tape=weights, mass_tree=masses, angle_tape=angles,
        leaf_scratch=leaf if streamed else 0, angle_scratch=angle if streamed else 0,
        column=column, final_cleanup=cleanup,
    )
