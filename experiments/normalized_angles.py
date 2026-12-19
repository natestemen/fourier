"""Base-four normalization before the reversible probability CORDIC.

The normalization is shared by both roots. A public unit numerator yields
a one-hot root using exactly the leading-pair indicators. No approximate
common shift or truncation precedes the restoring root computation.
"""
from functools import lru_cache

if __package__:
    from .exterior_angles import _angles, _scaled_root, _sum
    from .reversible_gate_ir import Wire
else:
    from exterior_angles import _angles, _scaled_root, _sum
    from reversible_gate_ir import Wire


def _leading(b, d):
    """One-hot number of leading zero pairs, capped at u-1 even for zero."""
    seen = 0
    hot = []
    for i in range(len(d)-2, 0, -2):
        live = b.bor(d[i], d[i+1])
        new = b.bor(seen, live)
        hot.append(b.bxor(seen, new))
        seen = new
    hot.append(b.bnot(seen))
    shift = []
    for j in range((len(hot)-1).bit_length()):
        s = 0
        for h in range(1, len(hot)):
            if (h >> j) & 1:
                s = b.bxor(s, hot[h])
        shift.append(s)
    return tuple(hot), tuple(shift)


def _shift(b, x, shift):
    for j, bit in enumerate(shift):
        start = 2 << j
        x = b.mux(bit, (0,)*start + x[:-start], x)
    return x


def _guard(bits):
    if type(bits) is not int or bits < 1:
        raise ValueError("positive number of angle bits required")
    return bits+4+(bits+3).bit_length()


def normalized_word(b, numerator, denominator, bits):
    """Compute the integer rotation index, retaining Boolean work until use.

    Set numerator=(1,) for a public numerator one. For gate accounting,
    dynamic words use equal widths and disjoint wires.
    """
    a, d = tuple(numerator), tuple(denominator)
    if not a or not d:
        raise ValueError("nonempty probability words required")
    for t in a+d:
        b._bit(t)
    g, steps = _guard(bits), bits+3
    u = (max(len(a), len(d))+1)//2
    count = g-u+1
    if count < 0:
        raise ValueError("input too wide for this root normalization")
    unit = a == (1,)
    a += (0,)*(2*u-len(a))
    d += (0,)*(2*u-len(d))
    delta = _sum(b, d+(0,), a+(0,), 1)
    live = b.band(b.bnot(delta[-1]), b.any_bits(delta[:-1]))
    hot, shift = _leading(b, d)
    x = (0,)*count+hot if unit else _scaled_root(b, _shift(b, a, shift), count)
    y = _scaled_root(b, _shift(b, delta[:-1], shift), count)
    x, y = x+(0,)*3, y+(0,)*3

    # The original signed-angle accumulator and full-precision updates.
    angle = b.const(0, g+3)
    for j, increment in enumerate(_angles(steps, g)):
        sign = y[-1]
        angle = _sum(b, angle, b.const(increment, len(angle)), sign)
        if j+1 < steps:
            x, y = (_sum(b, x, y[j:]+(y[-1],)*j, sign),
                    _sum(b, y, x[j:]+(x[-1],)*j, b.bnot(sign)))
    rounded = b.add(angle, b.const(1 << (g-bits-1), len(angle)), len(angle))[g-bits:]
    high = b.bor(rounded[bits], b.bnot(b.any_bits(a)))
    valid = b.band(live, b.bnot(rounded[-1]))
    low = b.band(valid, b.bnot(high))
    return tuple(b.band(low, t) for t in rounded[:bits]) + (b.band(valid, high),)


@lru_cache(maxsize=256)
def _arithmetic(width, bits, unit_numerator):
    if __package__:
        from .direct_clifford_cost import _CountingBuilder, _finite
    else:
        from direct_clifford_cost import _CountingBuilder, _finite
    b = _CountingBuilder(2*width)
    wires = tuple(Wire(i) for i in range(2*width))
    a = (1,) if unit_numerator else wires[:width]
    word = normalized_word(b, a, wires[width:], bits)
    if len(set(word)) != bits+1 or not all(isinstance(t, Wire) for t in word):
        raise ValueError("the rotation word must consist of independent wires")
    return _finite(b.counts), b.counts["ccx"]


@lru_cache(maxsize=256)
def normalized_cost(width, bits, *, unit_numerator=False, relative=False):
    """Count one normalized rotation with a shared phase gradient."""
    if __package__:
        from .direct_clifford_cost import GateCost, kickback_cost
    else:
        from direct_clifford_cost import GateCost, kickback_cost
    if type(width) is not int or width < 1:
        raise ValueError("positive probability width required")
    arithmetic, ccx = _arithmetic(width, bits, unit_numerator)
    kick = kickback_cost(bits)
    pairs = ccx if relative else 0
    return GateCost(2*(arithmetic.total-6*pairs)+kick.total,
                    2*(arithmetic.t_count-3*pairs)+kick.t_count)


@lru_cache(maxsize=256)
def best_rotation(width, bits, *, unit_numerator=False, relative=False):
    """Cheapest full gate count at the same specified angular precision."""
    if __package__:
        from .direct_clifford_cost import rotation_cost
    else:
        from direct_clifford_cost import rotation_cost
    common = dict(unit_numerator=unit_numerator, relative=relative)
    old = rotation_cost(width, bits, **common)
    if (width+1)//2 > _guard(bits)+1:
        return old
    new = normalized_cost(width, bits, **common)
    return min(old, new, key=lambda item: item.total)
