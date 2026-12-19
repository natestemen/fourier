"""Clifford+T counts for a concrete direct-induction QFT construction.

The CORDIC and gradient costs count gates in explicit templates. The rest
of direct_cost is a constructive upper bound. See the derivation, including
the clean-subspace and precision arguments, in
docs/qft/compiler/direct-clifford-cost.md.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from functools import lru_cache
from math import isqrt, ldexp, pi

if __package__:
    from .direct_qft_precision_schedule import column_precision_schedule, full_qft_column_error
    from .exterior_angles import _compute
    from .finite_gate_lowering import CCX_WORD, GridSynthesizer
    from .reversible_gate_ir import BooleanBuilder, Circuit, Gate, Wire
else:
    from direct_qft_precision_schedule import column_precision_schedule, full_qft_column_error
    from exterior_angles import _compute
    from finite_gate_lowering import CCX_WORD, GridSynthesizer
    from reversible_gate_ir import BooleanBuilder, Circuit, Gate, Wire


DEFAULT_EPSILON = Fraction(1, 10**6)
_CCX_T = sum(g.op in ("t", "tdg") for g in CCX_WORD)
_GRADIENT_BASIS = (Gate("s", (1,)), Gate("h", (1,)))


@dataclass(frozen=True)
class GateCost:
    total: int
    t_count: int


def _finite(counts):
    ccx = counts.get("ccx", 0)
    return GateCost(sum(counts.values()) + (len(CCX_WORD) - 1) * ccx,
                    counts.get("t", 0) + counts.get("tdg", 0) + _CCX_T * ccx)


def start_branch(circuit, added_row):
    """Enable the ordinal tree exactly on the blank-slot source sector."""
    enabled, = circuit.allocate(1)
    b = BooleanBuilder(circuit)
    b.copy_then_uncompute((b.eq(added_row, b.const(0, len(added_row))),), (enabled,))
    return enabled


def finish_branch(circuit, enabled, records, ordinal, added_row, last_pair):
    """Attach the selected box, erase the ordinal and clear start_branch.

    Each padded record is (active, row, column) with separate wires.
    last_pair holds the coordinates of label m. added_row tracks the
    shape difference through the subsequent transversal, even when
    label m leaves that row.
    """
    row, col = last_pair
    for i, (active, r, c) in enumerate(records):
        b = BooleanBuilder(circuit)
        match = b.eq(ordinal, b.const(i, len(ordinal)))
        hit = b.all_bits((enabled, active, match))
        for src, dst in zip(r + c + r, row + col + added_row, strict=True):
            circuit.ccx(hit, src, dst)
        b.uncompute()
    for i, (active, r, _) in enumerate(records):
        b = BooleanBuilder(circuit)
        hit = b.all_bits((enabled, active, b.eq(row, r)))
        for j, dst in enumerate(ordinal):
            if (i >> j) & 1:
                circuit.cx(hit, dst)
        b.uncompute()
    b = BooleanBuilder(circuit)
    b.copy_then_uncompute((b.eq(row, added_row),), (enabled,))
    circuit.release((enabled,))


def _add_mod(circuit, a, b, carry):
    """Cuccaro MAJ/UMA with no high carry output. Restore a and carry."""
    triples = tuple(zip(a, b, (carry,) + a[:-1], strict=True))
    for x, y, z in triples:
        circuit.cx(x, y)
        circuit.cx(x, z)
        circuit.ccx(y, z, x)
    for x, y, z in reversed(triples):
        circuit.ccx(y, z, x)
        circuit.cx(x, z)
        circuit.cx(z, y)


def kickback_ry(circuit, word, target, enable, gradient):
    """Emit a controlled Ry(pi * word / 2**bits), bits = len(word) - 1.

    Use distinct wires and a negative-exponent, little-endian Fourier
    gradient of length bits + 2. The addend and carry return to zero on
    any gradient input, even when the prepared state has a synthesis error.
    """
    if len(word) < 2 or len(gradient) != len(word) + 1:
        raise ValueError("expected bits+1 angle and bits+2 gradient wires")
    wires = tuple(word) + (target, enable) + tuple(gradient)
    if len(set(wires)) != len(wires):
        raise ValueError("expected separate wires")
    addend = circuit.allocate(len(gradient))
    carry, = circuit.allocate(1)
    for bit, out in zip(word, addend[:-1], strict=True):
        circuit.ccx(enable, bit, out)
    circuit.sdg(target)
    circuit.h(target)
    # Add -j on eigenvalue +1 of Y, +j on eigenvalue -1.
    circuit.x(target)
    for bit in addend + (carry,):
        circuit.cx(target, bit)
    _add_mod(circuit, addend, gradient, carry)
    for bit in addend + (carry,):
        circuit.cx(target, bit)
    circuit.x(target)
    circuit.h(target)
    circuit.s(target)
    for bit, out in zip(word, addend[:-1], strict=True):
        circuit.ccx(enable, bit, out)
    circuit.release(addend + (carry,))


@lru_cache(maxsize=128)
def kickback_counts(bits):
    """Finite cost, CX and CCX of the controlled adder with basis changes."""
    if not isinstance(bits, int) or bits < 1:
        raise ValueError("positive angle precision required")
    c = Circuit()
    kickback_ry(c, c.allocate(bits+1), *c.allocate(2), c.allocate(bits+2))
    counts = c.gate_counts
    return _finite(counts), counts["cx"], counts["ccx"]


def kickback_cost(bits):
    return kickback_counts(bits)[0]


class _CountingBuilder(BooleanBuilder):
    """Run the same wire-level logic as BooleanBuilder without storing gates."""

    def __init__(self, inputs):
        super().__init__(Circuit())
        self.next_wire = inputs
        self.counts = Counter()

    def _fresh(self):
        self.next_wire += 1
        return Wire(self.next_wire - 1)

    def _call(self, method, *args):
        self.counts[method.__name__] += 1


@dataclass(frozen=True)
class AngleTape:
    cost: GateCost
    cx: int
    ccx: int
    scratch: int


@lru_cache(maxsize=512)
def angle_tape(width, bits, unit_numerator=False, normalized=False):
    """One forward Boolean computation. Keep outputs and all intermediates."""
    if type(width) is not int or width < 1:
        raise ValueError("positive probability width required")
    b = _CountingBuilder(2 * width)
    inputs = tuple(Wire(i) for i in range(2 * width))
    a, d = (1,) if unit_numerator else inputs[:width], inputs[width:]
    if normalized:
        if __package__:
            from .normalized_angles import normalized_word
        else:
            from normalized_angles import normalized_word
        word = normalized_word(b, a, d, bits)
    else:
        word, _, _ = _compute(b, a, d, bits)
    if len(set(word)) != bits+1 or not all(isinstance(x, Wire) for x in word):
        raise ValueError("CORDIC output must consist of distinct wires")
    return AngleTape(_finite(b.counts), b.counts["cx"], b.counts["ccx"],
                     b.next_wire - 2*width)


@lru_cache(maxsize=128)
def rotation_cost(width, bits, *, unit_numerator=False, relative=False):
    """Exact count for distinct width-bit A,B and a separate quantum enable.

    For a Young generator use unit_numerator=True. The numerator is a
    public one and the builder can fold its entire square root.
    The gradient is shared. One forward use and one inverse use each cost
    this much, including all CORDIC and adder cleanup.
    """
    tape = angle_tape(width, bits, unit_numerator)
    arithmetic, rotation = tape.cost, kickback_cost(bits)
    # The angle's entire Boolean computation only controls the kickback.
    # In the relative-phase version use its actual physical adjoint.
    pairs = tape.ccx if relative else 0
    return GateCost(2 * (arithmetic.total - 6*pairs) + rotation.total,
                    2 * (arithmetic.t_count - 3*pairs) + rotation.t_count)


# Independently verify the finite preparation words, including their phases.
# The exact common denominator is 2**scale. A numerator (a,b,c,d) denotes
# a + b*sqrt(2) + i(c + d*sqrt(2)).
def _first_column(word):
    def plus(v, w, sign=1):
        return tuple(a + sign*b for a, b in zip(v, w, strict=True))

    def times_i(v):
        a, b, c, d = v
        return -c, -d, a, b

    def times_root(v):
        a, b, c, d = v
        return 2*b, a, 2*d, c

    u, v, scale = (1, 0, 0, 0), (0, 0, 0, 0), 0
    for g in word:
        if g.wires != ((0, 1) if g.op == "cx" else (1,)):
            raise ValueError("expected fixed control 0 and target 1")
        if g.op in ("x", "cx"):
            u, v = v, u
        elif g.op == "z":
            v = tuple(-x for x in v)
        elif g.op in ("s", "sdg"):
            v = times_i(v)
            if g.op == "sdg":
                v = tuple(-x for x in v)
        elif g.op == "h":
            u, v = times_root(plus(u, v)), times_root(plus(u, v, -1))
            scale += 1
        elif g.op in ("t", "tdg"):
            u = plus(u, u)
            v = times_root(plus(v, times_i(v), 1 if g.op == "t" else -1))
            scale += 1
        else:
            raise ValueError(f"unexpected synthesis instruction {g.op}")
    return u, v, scale


def _state_error_squared(word, j):
    """Rigorous squared distance bound to Ry(pi/2**j)|0>, control set."""
    u, v, scale = _first_column(word)
    unit = 1 << 256
    root = isqrt(2 * unit**2)

    def interval(a, b):
        lo, hi = sorted((b * root, b * (root + 1)))
        return ((a * unit + lo) >> scale, ((a * unit + hi) >> scale) + 1)

    def half(lo, hi):
        return isqrt((unit + lo)*unit//2), min(unit, isqrt((unit + hi)*unit//2)+1)

    # Bound cos(theta) first, then cos(theta/2) and sin(theta/2).
    lo = hi = -unit
    for _ in range(j):
        lo, hi = half(lo, hi)
    targets = (half(lo, hi), (0, 0), half(-hi, -lo), (0, 0))
    actual = (interval(*u[:2]), interval(*u[2:]), interval(*v[:2]), interval(*v[2:]))
    return Fraction(sum(max(abs(a-d), abs(b-c))**2
                        for (a, b), (c, d) in zip(actual, targets, strict=True)), unit**2)


@lru_cache(maxsize=128)
def gradient_counts(bits, epsilon=DEFAULT_EPSILON):
    """Count a single preparation and adjoint with joint error <= epsilon/16.

    Synthesis is allowed to fail. No count is returned for any word whose
    actual state error has not passed the integer certificate.
    """
    epsilon = Fraction(epsilon)
    if not isinstance(bits, int) or bits < 1 or not 0 < epsilon <= 1:
        raise ValueError("expected positive angle bits and 0 < epsilon <= 1")
    length = bits + 2
    tol = epsilon / (32 * length)
    synth = GridSynthesizer(float(tol / 2))
    counts = Counter(x=2)  # shared control
    for j in range(length):
        if j == 0:
            word = (Gate("x", (1,)),)
        elif Fraction(2, 1 << j) <= tol:
            word = ()
        else:
            word = synth.synthesize(ldexp(pi, -j)).controlled_word
        if _state_error_squared(word, j) > tol**2:
            raise ArithmeticError(f"gradient certification failed on bit {j}")
        counts.update(g.op for g in word + _GRADIENT_BASIS)
    return _finite({op: 2 * count for op, count in counts.items()}), 2*counts["cx"]


def gradient_cost(bits, epsilon=DEFAULT_EPSILON):
    return gradient_counts(bits, epsilon)[0]


@dataclass(frozen=True)
class DirectCost:
    degree: int
    angle_bits: int
    weight_bits: int
    generator_calls: int
    generator_rotation_gates: int
    generators: int
    branching: int
    weights: int
    tags: int
    reflections: int
    bookkeeping: int
    gradient: int

    @property
    def total(self):
        return (self.generators + self.branching + self.weights + self.tags
                + self.reflections + self.bookkeeping + self.gradient)


def _ceil_root(n):
    return isqrt(n-1) + 1


def _pow2(n):
    return 1 << (n-1).bit_length()


def _blocks(n):
    """Consecutive levels of constant round count and padded capacities."""
    m = 2
    while m <= n:
        r, k = _ceil_root(m), _pow2(_ceil_root(2*m)+1)
        d, records = _pow2(m+1), _pow2(2*m)
        end = min(n, r*r, (k-1)**2//2, d-1, records//2)
        yield m, end, r, k, d, records
        m = end + 1


def _sort_cost(records, s):
    """Bitonic sort, retained swap decisions and exact reversal."""
    depth = records.bit_length() - 1
    comparators = records * depth * (depth + 1) // 4
    return comparators * (140 * (4*s + 4) + 120)


def direct_core(n, angle_bits, weight_bits, *, s=None, mass=None, one_line=True,
                relative=False, normalize=False):
    """Price a fixed-width direct subroutine with an existing gradient.

    The caller supplies the precision and error budget. To amortize CORDIC
    counting across different degrees, choose s and mass large enough for
    all of them. Set one_line=False for already encoded transversal input.
    """
    if any(type(v) is not int or v < 1 for v in (n, angle_bits, weight_bits)):
        raise ValueError("degree and precisions must be positive integers")
    p, b = angle_bits, weight_bits
    min_s, min_mass = n.bit_length() + 2, b + 1 + _ceil_root(2*n).bit_length()
    s = min_s if s is None else s
    mass = min_mass if mass is None else mass
    if type(s) is not int or s < min_s or type(mass) is not int or mass < min_mass:
        raise ValueError("insufficient coordinate or mass width")
    if n == 1:
        return DirectCost(1, p, b, 0, 0, 0, 0, 0, 0, 0, 10*s, 0)

    if normalize:
        if __package__:
            from .normalized_angles import best_rotation as price
        else:
            from normalized_angles import best_rotation as price
    else:
        price = rotation_cost
    rotation = price(2*s, p, unit_numerator=True, relative=relative).total
    generator = rotation + 200*s*s + 5000*s
    # Both masses and their rotation words depend only on the external
    # shape. Keep the Boolean histories until amplification has finished.
    angle = price(mass, p, relative=relative).total - kickback_cost(p).total
    update = 2 * (300*s + 100*(s+2)*(b+1+s))
    controlled = kickback_cost(p).total + 200*s

    calls = branching = weights = tags = reflections = 0
    # Input conversion, S_1 initialization and final erasure of both column caches.
    final_records = _pow2(2*n)
    conversion = 500*s*(n*(n-1)//2) if one_line else 0
    bookkeeping = (conversion + 10*s
                   + 4*_sort_cost(final_records, s) + 10000*s*final_records)
    for first, last, r, k, d, records in _blocks(n):
        levels = last - first + 1
        columns = (2*r+1) * levels
        calls += (2*r+1) * (levels*(first+last-2)//2)
        branching += levels * (k-1)*angle + columns * ((k-1)*controlled + k*500*s)
        weights += levels * (k*(k-1)*update + (k-1)*54*mass)
        tags += columns * d * controlled
        # On the alternating invariant subspaces the source and target
        # checks are local. No validity predicate is assumed to be free.
        reflections += levels * (2*r) * 500*s
        bookkeeping += levels * (2*_sort_cost(records, s) + 15000*s*records)

    return DirectCost(n, p, b, calls, calls*rotation, calls*generator, branching,
                      weights, tags, reflections, bookkeeping, 0)


def direct_widths(n, epsilon=DEFAULT_EPSILON):
    """Public angle and weight precisions for the complete channel."""
    eta = full_qft_column_error(n, epsilon) / 2
    if n == 1:
        return 1, 1
    schedule = column_precision_schedule(n, eta)
    return schedule.angle_bits + 2, schedule.weight_bits


def direct_cost(n, epsilon=DEFAULT_EPSILON, *, relative=False, normalize=False):
    """Upper bound for one-line input, row-word output and channel error epsilon."""
    epsilon = Fraction(epsilon)
    p, b = direct_widths(n, epsilon)
    if n == 1:
        return direct_core(n, p, b)
    core = direct_core(n, p, b,
                       relative=relative, normalize=normalize)
    return replace(core, gradient=gradient_cost(core.angle_bits, epsilon).total)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int, nargs="+")
    parser.add_argument("--epsilon", type=Fraction, default=DEFAULT_EPSILON)
    args = parser.parse_args()
    for degree in args.n:
        result = direct_cost(degree, args.epsilon)
        print({**asdict(result), "total": result.total})
