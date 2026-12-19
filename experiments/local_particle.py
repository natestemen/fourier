"""One common coin and a comparator in place of computed particle angles.

The particle port takes signed log2 squared residues with b fractional
bits. Only the star geometry of the finite open cell is needed. The
geometry, log formation, and both wedge conventions are external.
See docs/qft/compiler/local-particle.md for operator error and charging.
"""
from dataclasses import dataclass
from functools import lru_cache
from math import isqrt

from .exterior_compiler import _scale
from .fast_log_masses import _exp_fraction, _exp_price, _log_entry
from .normalized_masses import _mul_cost


@dataclass(frozen=True)
class Cost:
    rounds: int
    coin_bits: int
    coarse_bits: int
    per_particle: int
    setup: int
    total: int
    error_coefficient: int


def _lg(n):
    return (n-1).bit_length()


def error_coefficient(k):
    """Multiply by 2**-b. Includes all K particle slots and the two wedges."""
    return k*(40*(1+isqrt(k-1))+3*k.bit_length())


def _mantissa(b):
    return b+_lg(3*((b+5+7)//8))+4


@lru_cache(maxsize=8192)
def price(k, d, b, q, relative=False):
    """One tick, q public particle slots. Use exact CCX on launch logic.

    The optional relative-phase convention discounts only reversible
    log-table formation outside this walk. No angle calls are needed.
    """
    if (any(type(x) is not int or x <= 0 for x in (k, d, b, q))
            or b < 16 or q > k or k > 1 << d):
        raise ValueError("invalid capacity, width, precision or block size")
    r, t = _lg(k), 1+isqrt(k-1)
    m, h = b+r+4, r+5
    # Signed numerator sum with 4 more fractional bits. Capture a star
    # tag and active flags. Coarse tags are arithmetic shifts of the sum.
    e = (4*d+4).bit_length()+3
    u, z = b+4+e, e+4
    a = max(1, r)
    setup = 2*k*(24*u+u+4*24*(a+1)+15*u+120)
    # Per target: unsigned absolute gap, masking to 1, top digits,
    # coarse exponent and a saturating right shift, prefix sum.
    gap = 2*(25*d+1)+2*18*d+40
    top = d*(24+4*15+d.bit_length())+16*22
    envelope = 3*26*z + 16*(17+h+1) + 18*e*(h+1)
    prefix = 24*h + 25 + 15*h
    # A full target list scan. Keep the prefix tape through the coin
    # offset subtraction. Use direct unary reads from the source lists.
    source = 2*((1 << a)*18 + 15*k*(u+d+3))
    scan = 2*k*(gap+top+envelope+prefix)
    decode = 2*k*(24*h+20) + k*(a+2)
    offset = 2*((1 << a)*18+15*k*h)+34*h
    # Only one of the two launches checks the fine threshold.
    p = _mantissa(b)
    exp = _exp_price(b+5, p)[0].total
    w = p+m+2*d+e+6
    fine = (source+2*(gap+24*u+exp+_mul_cost(m+1, d).total
                      + 24*(m+1)+26*e+18*e*w+24*w+100))
    misc = 200*(m+a+d+1)
    launch = source + scan + decode + offset + misc
    # One of each launch and 2t reflections per particle.
    reflections = 2*t*(32*(m+a+4)+8)
    per = (2*t+1)*(2*launch+fine) + reflections + 17*a + 50*(a+1)
    return Cost(t, m, h, per, setup, setup+q*per, error_coefficient(k))


@dataclass(frozen=True)
class Interval:
    """One aligned pair of coarse intervals and a common accepted prefix."""
    slots: int
    accepted: int
    sign: int


@lru_cache(maxsize=256)
def _scale_log(t, b):
    # Dyadic approximation of log2(sin^2(theta)), with b+4 fractional bits.
    f = b+2*(2*t+1).bit_length()+6
    squared = _scale(1, t, f)
    return _log_entry(squared, b+4)-(f << (b+4))


def _root16(n):
    for _ in range(4):
        n = isqrt(n)
    return n


def _floor_log(gap):
    leading = gap.bit_length()-1
    top = (gap << 4) >> leading
    return 16*leading+(top**16).bit_length()-1-64


def _capacity(exponent, h):
    whole, low = divmod(exponent, 16)
    if whole >= 0:
        raise ValueError("coarse amplitude has no slack")
    return 1+(_root16(1 << (16*h+low)) >> -whole)


def _pair(cfg, b, x, y, sx, sy):
    gap = abs(x-y) if y is not None else 1
    exponent = (sx >> (b+1)) + (sy >> (b+1)) + 2 - _floor_log(gap)
    slots = _capacity(exponent, cfg.coarse_bits)
    high, fraction = divmod(sx+sy, 1 << (b+5))
    p = _mantissa(b)
    w = _exp_fraction(fraction, b+5, p)
    shift = cfg.coin_bits+high+1-p
    accepted = (w << max(0, shift))//(gap << max(0, -shift))
    if accepted > slots << (cfg.coin_bits-cfg.coarse_bits):
        raise ArithmeticError("coarse interval underflow")
    return Interval(slots, accepted, 1 if y is None or x > y else -1)


def intervals(k, d, b, xs, ys, log_x, log_y):
    """Active star geometry. Logs are signed integers scaled by 2^b."""
    cfg = price(k, d, b, 1)
    n, count = len(xs), len(ys)
    if (n > k or count != max(0, n-1) or len(log_x) != n or len(log_y) != count
            or any(not 0 <= x < 1 << d for x in xs)
            or any(not xs[i] < y < xs[i+1] for i, y in enumerate(ys))):
        raise ValueError("invalid interlacing star geometry or log lists")
    if n == 0:
        return ()
    scale = _scale_log(cfg.rounds, b)
    rows = tuple(tuple(_pair(cfg, b, x, y, (lx << 4)+scale, ly << 4)
                       for y, ly in zip(tuple(ys)+(None,), tuple(log_y)+(0,), strict=True))
                 for x, lx in zip(xs, log_x, strict=True))
    for line in (*rows, *zip(*rows)):
        if sum(pair.slots for pair in line) >= 1 << cfg.coarse_bits:
            raise ArithmeticError("coarse interval overflow")
    return rows


def _decoder(tape, word):
    c = tape.c
    level = [tape.constant(1, 1)[0]]
    for bit in reversed(word):
        nxt = []
        for left in level:
            right = tape.bit()
            c.ccx(left, bit, right)
            c.cx(right, left)
            nxt.extend((left, right))
        level = nxt
    return level


def emit_interval(c, ends, coin_high, target, miss, enable):
    """Reversible rank and offset, preserving the supplied quantum endpoints.

    The caller supplies zero endpoints on disabled slots. A valid endpoint
    array is nondecreasing, ending strictly below the top of the coin range.
    The lower coin bits are untouched. Zero targets give the intended action,
    while arbitrary initial targets still leave the Boolean work clean.
    """
    from .direct_clifford_cost import _add_mod
    from .stream_frontier import _Tape

    if (not ends or not coin_high or not target or len(ends) > 1 << len(target)
            or any(len(end) != len(coin_high) for end in ends)):
        raise ValueError("wrong interval widths")
    tape = _Tape(c)
    flags = [tape.greater(end, coin_high) for end in ends]
    for j in reversed(range(1, len(flags))):
        c.cx(flags[j-1], flags[j])
    tape.freeze()
    c.cx(enable, miss)
    for j, bit in enumerate(flags):
        c.cx(bit, miss)
        for l, dst in enumerate(target):
            if j >> l & 1:
                c.cx(bit, dst)
    tape.close()

    tape = _Tape(c)
    onehot = _decoder(tape, target)
    start = tape.new(len(coin_high))
    for flag, prev in zip(onehot[1:], ends[:-1]):
        for src, dst in zip(prev, start, strict=True):
            c.ccx(flag, src, dst)
    carry = tape.bit()
    tape.freeze()
    first = len(c.gates)
    _add_mod(c, start, coin_high, carry)
    # The ripple gates are self-adjoint. Reverse their order for subtraction.
    c.gates[first:] = reversed(c.gates[first:])
    tape.close()


def emit_prefix_step(c, x, y, star, sx_high, sy_high, live, previous):
    """One forward coarse pair update. Keep the tape until the adjoint.

    The signed tags are (sx,sy) from _pair shifted right by b+1 bits.
    Both have width e+4. The caller provides a zero sy tag at the star.
    """
    from .normalized_masses import _add, _mux, _sub
    from .stream_frontier import _Tape

    d, h, z = len(x), len(previous), len(sx_high)
    if not d or not h or len(y) != d or len(sy_high) != z or z < 5:
        raise ValueError("wrong prefix widths")
    tape = _Tape(c)
    left, above = _sub(c, x, y)
    right, _ = _sub(c, y, x)
    gap = _mux(c, star, tape.constant(1, d), _mux(c, above, left, right))

    msb = tape.new(z-4)
    top = tape.new(4)
    occupied = tape.bit()
    for i in reversed(range(d)):
        hit = tape.bit()
        c.x(occupied)
        c.ccx(occupied, gap[i], hit)
        c.x(occupied)
        c.cx(hit, occupied)
        for j, out in enumerate(msb):
            if i >> j & 1:
                c.cx(hit, out)
        for j, out in enumerate(top):
            if i+j >= 4:
                c.ccx(hit, gap[i+j-4], out)
    low = tape.new(4)
    for j, hit in enumerate(_decoder(tape, top)):
        value = _floor_log(16+j) - 64
        for l, bit in enumerate(low):
            if value >> l & 1:
                c.cx(hit, bit)
    s, _ = _add(c, sx_high, sy_high)
    s, _ = _add(c, s, tape.constant(2, z))
    exp, _ = _sub(c, s, low+msb)
    # exp//16 is negative, so complementing gives the remaining shift
    # after a single mandatory right shift (public wiring).
    data = tape.new(h+1)
    for j, hit in enumerate(_decoder(tape, exp[:4])):
        value = _root16(1 << (16*h+j))
        for l, bit in enumerate(data):
            if value >> l & 1:
                c.cx(hit, bit)
    word = data[1:]
    for j, bit in enumerate(exp[4:]):
        count = min(1 << j, h)
        alt = word[count:]+tape.new(count)
        word = _mux(c, bit, word, alt)
    masked = tape.new(h)
    for bit, dst in zip(word, masked, strict=True):
        c.ccx(live, bit, dst)
    return _add(c, previous, masked, live)[0]


def emit_threshold(c, x, y, star, sx, sy, coin, b):
    """Forward acceptance comparison and gap sign. Retain history until use.

    The selected words sx and sy have b+4 fractional bits. Their sum
    reinterpreted at b+5 fractional bits is log2(lambda * alpha * beta).
    A star has sy=0. The caller masks misses and enables sign and flag.
    """
    from .fast_log_masses import _factor
    from .normalized_masses import _add, _mux, _multiply, _sub
    from .stream_frontier import _Tape

    tape = _Tape(c)
    d, e, m = len(x), len(sx)-b-4, len(coin)
    if not d or not m or len(y) != d or len(sx) != len(sy) or e < 2 or b < 16:
        raise ValueError("wrong threshold widths")
    f, p = b+5, _mantissa(b)
    left, above = _sub(c, x, y)
    right, _ = _sub(c, y, x)
    gap = _mux(c, star, tape.constant(1, d), _mux(c, above, left, right))
    negative = tape.bit()
    c.x(above)
    c.x(star)
    c.ccx(above, star, negative)
    c.x(star)
    c.x(above)
    total, _ = _add(c, sx, sy)
    fraction = tape.new((-f) % 8)+total[:f]
    whole = total[f:]+total[-1:]
    result = ()
    for j in range(1, len(fraction)//8+1):
        start = len(fraction)-8*j
        hot = _decoder(tape, fraction[start:start+8])
        constants = [_factor(j, digit, p) for digit in range(256)]
        operand = tape.new(p)
        for level, dst in enumerate(operand):
            flags = [int(value >> level & 1) for value in constants]
            invert = int(sum(flags) > 128)
            if invert:
                c.x(dst)
            for flag, src in zip(flags, hot, strict=True):
                if flag != invert:
                    c.cx(src, dst)
        result = _multiply(c, result, operand)[p-1:2*p-1] if result else operand
    z = tape.advance(coin+(tape.bit(),), tape.constant(1, 1)[0])
    lhs = tape.new(p-1)+_multiply(c, z, gap)
    rhs = tape.new(m+d)+result
    amount = _sub(c, tape.constant(d, e), whole)[0]
    for j, bit in enumerate(amount):
        count = min(1 << j, len(rhs))
        alt = rhs[count:]+tape.new(count)
        rhs = _mux(c, bit, alt, rhs)
    return tape.greater(lhs, rhs), negative


@dataclass(frozen=True)
class Record:
    """Prepared uniform-width node. The log includes the public scaling on X."""
    coord: tuple
    weight: tuple
    live: object
    star: object


def _read(c, records, rank):
    from .stream_frontier import _Tape

    d, u = len(records[0].coord), len(records[0].weight)
    tape = _Tape(c)
    output = tape.new(d+u+2)
    for flag, node in zip(_decoder(tape, rank), records):
        for src, dst in zip(node.coord+node.weight+(node.live, node.star), output, strict=True):
            c.ccx(flag, src, dst)
    return Record(output[:d], output[d:d+u], output[-2], output[-1])


def _hadamard(c, enable, target):
    # U Z U* = H for U = S H T H S*. Phases of U and U* cancel.
    c.sdg(target)
    c.h(target)
    c.tdg(target)
    c.h(target)
    c.s(target)
    c.h(target)
    c.cx(enable, target)
    c.h(target)
    c.sdg(target)
    c.h(target)
    c.t(target)
    c.h(target)
    c.s(target)


def emit_launch(c, rows, cols, b, row_rank, col_rank, coin, row_miss, col_miss,
                reject, enable, *, column, prepare=True):
    """Literal launch after record setup. The suffix alone is a basis permutation.

    Supply equal-length padded arrays, including an explicit star at the
    last live column. This emitter leaves all work in zero after the call.
    It retains the wires for inspection, rather than recycling this tape.
    """
    from .stream_frontier import _Tape

    k = len(rows)
    d = len(rows[0].coord)
    cfg = price(k, d, b, 1)
    if (k != len(cols) or len(coin) != cfg.coin_bits
            or len(row_rank) != max(1, _lg(k)) or len(row_rank) != len(col_rank)):
        raise ValueError("wrong launch widths")
    if prepare:
        for bit in coin:
            _hadamard(c, enable, bit)
    source, target = (col_rank, row_rank) if column else (row_rank, col_rank)
    miss = col_miss if column else row_miss
    tape = _Tape(c)
    selected = _read(c, cols if column else rows, source)
    present = tape.bit()
    c.ccx(enable, selected.live, present)
    prefix = tape.new(cfg.coarse_bits)
    ends = []
    for partner in rows if column else cols:
        live = tape.bit()
        c.ccx(present, partner.live, live)
        x, y = (partner, selected) if column else (selected, partner)
        sx = x.weight[b+1:]+x.weight[-1:]
        sy = y.weight[b+1:]+y.weight[-1:]
        prefix = emit_prefix_step(c, x.coord, y.coord, y.star, sx, sy, live, prefix)
        ends.append(prefix)
    tape.freeze()
    emit_interval(c, ends, coin[-cfg.coarse_bits:], target, miss, enable)
    if column:
        fine = _Tape(c)
        x = _read(c, rows, target)
        bad, negative = emit_threshold(c, x.coord, selected.coord, selected.star,
                                       x.weight, selected.weight, coin, b)
        allow, phase = fine.new(2)
        c.x(miss)
        c.ccx(enable, miss, allow)
        c.x(miss)
        c.ccx(allow, negative, phase)
        fine.freeze()
        c.ccx(allow, bad, reject)
        c.z(phase)
        fine.close()
    tape.close()
