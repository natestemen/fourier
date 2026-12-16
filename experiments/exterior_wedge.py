"""Compile clean variable-degree antisymmetrization to elementary gate IR.

For increasing distinct labels x[0:v] and a zero suffix this sends

    |x> -> sum_p sign(p) |x[p]> / sqrt(v!)

on the first v slots. The degree is preserved. Only the angles preparing
the independent insertion ranks require approximation. All routing and
erasure is generated as a fixed list of X, CX, CCX and Z gates.

The rank decoder follows the public value-interval tree of
transversal_encoding_probe. Rather than writing a permutation and doing
a second lookup, we move the labels through the decoder's sorting network
in reverse. The inverse code is computed by prefix ranking the new labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import isqrt, pi

if __package__:
    from .reversible_gate_ir import BooleanBuilder, Circuit, Wire
else:
    from reversible_gate_ir import BooleanBuilder, Circuit, Wire


@dataclass(frozen=True)
class WedgeReport:
    capacity: int
    gate_count: int
    rotations: int
    rounded_rotations: int
    rounding_error_bound: float


@lru_cache(maxsize=256)
def _angle(left, right, bits):
    """Dyadic approximation to 2 atan sqrt(right/left), 0 < right <= left.

    Approximate u=sqrt(right)/(sqrt(left)+sqrt(left+right)) from below
    by integer square roots. The rounded angle differs by < 2^-bits.
    The IR stores doubles, so keep numerator length below the mantissa.
    """
    if right == left:
        return pi/2
    scale = 1 << (bits+8)
    top = isqrt(right*scale**2)
    bottom = isqrt(left*scale**2)+isqrt((left+right)*scale**2)+2
    u = Fraction(top, bottom)
    # u <= sqrt(2)-1. Omitting the rest costs <= 4 * 2^(-2m-1).
    terms = (bits+10)//2
    val = 4*sum((-1)**j * u**(2*j+1)/(2*j+1) for j in range(terms))
    return round(val * (1 << bits)) / (1 << bits)


def _comparators(n):
    """Batcher's odd-even mergesort. The omitted high slots are +infinity."""
    def merge(start, size, gap):
        step = 2*gap
        if step < size:
            yield from merge(start, size, step)
            yield from merge(start+gap, size, step)
            for i in range(start+gap, start+size-gap, step):
                yield i, i+gap
        else:
            yield start, start+gap

    def sort(start, size):
        if size > 1:
            yield from sort(start, size//2)
            yield from sort(start+size//2, size//2)
            yield from merge(start, size, 1)

    for i, j in sort(0, 1 << (n-1).bit_length()):
        if j < n:
            yield i, j


def _switch(builder, flag, a, b):
    """Symbolic swap, with every Boolean dependency on the builder's tape."""
    delta = tuple(builder.band(flag, builder.bxor(x, y)) for x, y in zip(a, b, strict=True))
    return (tuple(builder.bxor(x, d) for x, d in zip(a, delta)),
            tuple(builder.bxor(y, d) for y, d in zip(b, delta)))


def _sort(builder, keys, payload):
    records = [k+p for k, p in zip(keys, payload, strict=True)]
    switches = []
    width = len(keys[0])
    for i, j in _comparators(len(records)):
        flag = builder.ult(records[j][:width], records[i][:width])
        records[i], records[j] = _switch(builder, flag, records[i], records[j])
        switches.append((i, j, flag))
    return [r[width:] for r in records], switches


def _route(circuit, flag, a, b):
    """Conditional exchange on actual data, separate from the Boolean tape."""
    if flag == 0:
        return
    for x, y in zip(a, b, strict=True):
        if flag == 1:
            circuit.swap(x, y)
        else:
            circuit.cx(x, y)
            circuit.ccx(flag, y, x)
            circuit.cx(x, y)


def _decode(circuit, builder, digits, slots):
    # Root and children are in descending original-index order. Digit
    # r_i selects the r_i-th unassigned value, counting from zero.
    n = len(slots)
    if n < 2:
        return
    width = len(digits[0])
    lo = n//2
    left = builder.const(lo, width)
    keys, children = [], []
    for i, digit in enumerate(digits):
        lower = builder.ult(digit, left)
        local = builder.mux(lower, digit, builder.sub(digit, left))
        keys.append(builder.const(i, width) + (builder.bnot(lower),))
        children.append(local)
        left = builder.sub(left, (lower,))
    ordered, switches = _sort(builder, keys, children)
    # Slots enter in increasing **value** order. Reverse each level
    # after its children, then reverse the descending root order.
    _decode(circuit, builder, ordered[:lo], slots[:lo])
    _decode(circuit, builder, ordered[lo:], slots[lo:])
    for i, j, flag in reversed(switches):
        _route(circuit, flag, slots[i], slots[j])


def _rank(builder, keys, width):
    """For each item count smaller earlier keys. All keys are distinct."""
    n = len(keys)
    if n == 1:
        return [builder.const(0, width)]
    lo = n//2
    within = _rank(builder, keys[:lo], width)+_rank(builder, keys[lo:], width)
    left, switches = _sort(builder, keys, [(int(i < lo),) for i in range(n)])
    count = builder.const(0, width)
    counts = []
    for (flag,) in left:
        counts.append(count)
        count = builder.add(count, (flag,))
    for i, j, flag in reversed(switches):
        counts[i], counts[j] = _switch(builder, flag, counts[i], counts[j])
    return within[:lo]+[builder.add(x, y) for x, y in zip(within[lo:], counts[lo:])]


def _prepare(circuit, digit, i, degree, bits):
    # If inactive write the public final rank i. Otherwise draw 0..i.
    b = BooleanBuilder(circuit)
    active = b.ult(b.const(i, len(degree)), degree)
    inactive = b.bnot(active)
    rounded = 0
    for j in reversed(range(i.bit_length())):
        target = digit[j]
        if i >> j & 1:
            circuit.xor_into(inactive, target)
        # A prefix strictly below the last valid leaf has a full binary
        # subtree. Only the boundary prefix can need a nonuniform angle.
        gate = BooleanBuilder(circuit)
        boundary = gate.eq(digit[j+1:], gate.const(i >> (j+1), len(digit)-j-1))
        full = gate.band(active, gate.bnot(boundary))
        circuit.ry(pi/2, target, full)
        if i >> j & 1:
            left, right = 1 << j, (i & ((1 << j)-1))+1
            partial = gate.band(active, boundary)
            circuit.ry(_angle(left, right, bits), target, partial)
            rounded += int(left != right and partial != 0)
        gate.uncompute()
    b.uncompute()
    # Inversions contributed by this digit are i - r_i. Conjugate Z
    # to implement the constant part too. Inactive slots have r_i=i.
    if i & 1:
        circuit.x(digit[0])
    circuit.z(digit[0])
    if i & 1:
        circuit.x(digit[0])
    return rounded


def _pair(circuit, slots, degree):
    b = BooleanBuilder(circuit)
    active = b.ult(b.const(1, len(degree)), degree)
    if active != 0:
        flag, = circuit.allocate(1, "wedge.swap")
        circuit.ry(pi/2, flag, active)
        circuit.z(flag)
        _route(circuit, flag, *slots)
        # Keep this predicate disjoint from the preparation control tape.
        e = BooleanBuilder(circuit)
        circuit.xor_into(e.band(active, e.ult(slots[1], slots[0])), flag)
        e.uncompute()
        circuit.release((flag,))
    b.uncompute()


def antisymmetrize(circuit: Circuit, slots, degree, *, bits=12):
    """Append the sorted-subset -> first-quantized wedge isometry.

    slots is a sequence of disjoint little-endian Wire words. degree is
    a little-endian word of Wire or Boolean constants, or a public int.
    On the promised sector, degree <= len(slots), the first degree words
    are strictly increasing, and the other words are zero. The inverse
    is the adjoint of the emitted trace. bits controls public angle
    rounding only; add finite_gate_lowering's synthesis bound separately.
    """
    slots = tuple(tuple(s) for s in slots)
    k = len(slots)
    if not isinstance(bits, int) or not 1 <= bits <= 48:
        raise ValueError("angle bits must be in 1..48")
    if isinstance(degree, int):
        if not 0 <= degree <= k:
            raise ValueError("degree outside capacity")
        degree = BooleanBuilder.const(degree, max(1, k.bit_length()))
    degree = tuple(degree)
    if len(degree) < k.bit_length():
        raise ValueError("degree register too narrow")
    if any(not isinstance(z, Wire) and z not in (0, 1) for z in degree):
        raise ValueError("invalid degree word")
    if any(not s or len(s) != len(slots[0]) for s in slots):
        raise ValueError("slots require a common nonzero width")
    labels = tuple(w for slot in slots for w in slot)
    if not all(isinstance(w, Wire) for w in labels):
        raise ValueError("slot labels must be wires")
    wires = labels + tuple(w for w in degree if isinstance(w, Wire))
    if len(set(wires)) != len(wires):
        raise ValueError("registers must be disjoint")
    start = len(circuit.gates)
    rounded = 0
    if k == 2:
        _pair(circuit, slots, degree)
    elif k > 2:
        width = k.bit_length()
        digits = [circuit.allocate(width, "wedge.rank") for _ in slots]
        for i in range(1, k):
            rounded += _prepare(circuit, digits[i], i, degree, bits)
        route = BooleanBuilder(circuit)
        _decode(circuit, route, digits[::-1], slots)
        for i in range(k//2):
            _route(circuit, 1, slots[i], slots[-1-i])
        route.uncompute()
        erase = BooleanBuilder(circuit)
        keys = [erase.const(i, width)+slot+(erase.ule(degree, erase.const(i, width)),)
                for i, slot in enumerate(slots)]
        ranks = _rank(erase, keys, width)
        flat = tuple(w for rank in digits for w in rank)
        erase.copy_then_uncompute((b for rank in ranks for b in rank), flat)
        circuit.release(flat)
    gates = circuit.gates[start:]
    rotations = sum(g.op in ("ry", "cry") for g in gates)
    return WedgeReport(k, len(gates), rotations, rounded, rounded*2.**(-bits-1))
