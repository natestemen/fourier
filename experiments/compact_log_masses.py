"""Low-space core convolution and streamed tail products.

This keeps the integer algorithm in fast_log_masses. Butterflies retain
one discarded bit instead of two complete word histories. The leaves,
exponentials, final quotients and prefix updates reuse scratch.
"""
from dataclasses import dataclass
from functools import lru_cache

from .direct_clifford_cost import _add_mod
from .fast_log_masses import (
    _decompose, _exp_price, _log, _routing_price, at_radius,
)
from .normalized_masses import _mul_space, _shift_space
from .shared_lookup_cost import GateCount


def butterfly(circuit, a, b, carry, lost, *, negative=False):
    """Write a+b,a-b modulo 2^w into a permuted layout; lose one bit.

    The w-bit words, clean reusable carry and clean lost bit are disjoint.
    Return new wire views, not copies. Retain the displaced top bit of b
    until the physical adjoint. A negative twiddle swaps the output views.
    """
    if not a or len(a) != len(b):
        raise ValueError("expected equal nonempty words")
    _add_mod(circuit, b, a, carry)
    twice = (lost,) + b[:-1]
    for bit in twice:
        circuit.x(bit)
    circuit.x(carry)
    _add_mod(circuit, a, twice, carry)
    circuit.x(carry)
    return ((twice, a) if negative else (a, twice)), b[-1]


def _add(w):
    return GateCount(0, 4*w, 2*w)


def butterfly_cost(w):
    return 2*_add(w) + GateCount(w+2)


def fft_cost(length, c, w):
    """One direction through the whole scaled convolution."""
    count = leaf = length
    gates = GateCount()
    retained = 1  # reusable ripple carry
    for m, leaf in _decompose(length):
        butterflies = count*_log(2*m)
        gates += butterflies*(butterfly_cost(c) + butterfly_cost(w))
        # Fold with addition into the low half, keeping the old high
        # half. A negative coefficient uses the inverse addition.
        gates += count*_add(w)
        retained += 2*butterflies
        count *= 2
    # Forward charge and inverse product arrays, all zero extensions and
    # unused high halves included. Input charges are sign-extended once
    # by the routing layer; all other expansion is by wiring.
    retained += count*(c+w)
    # Keep leaf decoders for one output at a time. Select a constant
    # multiple on a fresh word, add into the accumulator and unselect.
    for j in range(0, c, 4):
        size = 1 << min(4, c-j)
        decoder = GateCount(1, size-1, size-1)
        select = GateCount(w, w*(size//2))
        gates += count*leaf*(2*(decoder+select)+_add(w))
    return gates, retained+w+16


@dataclass(frozen=True)
class Compact:
    radius: int
    table: GateCount
    space: int


def compact_at(cfg):
    """Fresh wire ceiling and count including the complete table adjoint."""
    L = cfg.layout
    n, t = L.nodes, cfg.tail_x+cfg.tail_y
    d, e, p, u, w = L.d, L.e, cfg.mantissa, L.mass, L.prefix
    fft, fs = fft_cost(4*cfg.radius, cfg.charge_bits, cfg.fft_bits)
    _, rs = _routing_price(L, cfg.radius, cfg.frac+e, cfg.charge_bits)
    # The local arithmetic is immediately reversed after copying out one
    # mass. Copy out each prefix pair similarly. Double for final cleanup.
    copies = (n+t)*u + n*(2*w+d)
    gates = (2*fft + cfg.routing + 2*(cfg.exponentials+cfg.pairs+cfg.finish)
             + GateCount(0, 2*copies))
    _, es = _exp_price(cfg.frac, p)
    pair_space = (10*d+16+_mul_space(p, d)+d+1+e
                  + _shift_space(p+d, p, d.bit_length()) + 2*e+1)
    digits = L.b+4*d+4
    divide = (2*(p+e)+6*e+4 + digits*(4*(p+1)+2)
              + _shift_space(digits, u+1, e) + 4*u)
    prefix = _mul_space(u, d)+2*(w-u)+4*w+2*d+2
    work = max(es+t*pair_space+divide, n*pair_space+divide, prefix)
    return Compact(cfg.radius, gates, rs+fs+copies+2*(2*w+d)+work)


@lru_cache(maxsize=4096)
def compact_plan(n, k, d, b, *, star=True, relative=False):
    plans = (compact_at(at_radius(n, k, d, b, 1 << j, star=star))
             for j in range(n.bit_length()))
    return min(plans, key=lambda v: v.table.relative_total if relative else v.table.total)


def _transform(circuit, rows, carry, *, inverse=False):
    """In-place radix two transform. No physical permutations for twiddles."""
    m = len(rows)
    if m == 1:
        return rows
    even = _transform(circuit, rows[::2], carry, inverse=inverse)
    odd = _transform(circuit, rows[1::2], carry, inverse=inverse)
    size = len(rows[0])
    stride = (2*size//m)*(-1 if inverse else 1)
    outputs = [None]*m
    for j, (a, b) in enumerate(zip(even, odd)):
        plus, minus = [], []
        for i, word in enumerate(a):
            wraps, index = divmod(i-j*stride, size)
            lost, = circuit.allocate(1)
            (u, v), _ = butterfly(circuit, word, b[index], carry, lost,
                                  negative=bool(wraps % 2))
            plus.append(u)
            minus.append(v)
        outputs[j], outputs[j+m//2] = plus, minus
    return outputs


def _select(circuit, window, high, coefficient, unary, answer):
    """Write coefficient times one signed or unsigned four-bit window."""
    flags = unary[:1]
    circuit.x(flags[0])
    for control in reversed(window):
        expanded = []
        for i, left in enumerate(flags):
            right = unary[len(flags)+i]
            circuit.ccx(left, control, right)
            circuit.cx(right, left)
            expanded.extend((left, right))
        flags = tuple(expanded)
    size = len(flags)
    constants = [coefficient*(i-size if high and 2*i >= size else i) for i in range(size)]
    for i, target in enumerate(answer):
        column = [(z >> i) & 1 for z in constants]
        complement = 2*sum(column) > size
        if complement:
            circuit.x(target)
        for flag, bit in zip(flags, column):
            if bit != complement:
                circuit.cx(flag, target)


def _leaf(circuit, words, kernel, carry, unary, scratch):
    out = []
    for j in range(len(words)):
        accum = circuit.allocate(len(scratch))
        for i, source in enumerate(words):
            coeff = kernel[j-i] if j >= i else -kernel[j-i]
            for start in range(0, len(source), 4):
                before = len(circuit.gates)
                _select(circuit, source[start:start+4], start+4 >= len(source),
                        coeff << start, unary, scratch)
                selection = circuit.gates[before:]
                _add_mod(circuit, scratch, accum, carry)
                circuit.append(g.inverse() for g in reversed(selection))
        out.append(accum)
    return out


def _convolve(circuit, words, kernel, carry, unary, scratch):
    from .fast_log_masses import _fft
    n = len(words)
    if n <= 4:
        return _leaf(circuit, words, kernel, carry, unary, scratch)
    m, size = next(_decompose(n))
    padding = [[circuit.allocate(len(words[0])) for _ in range(size)] for _ in range(m)]
    rows = [words[j::m] for j in range(m)]+padding
    charged = _transform(circuit, rows, carry)
    # Classical constant precomputation, including kernel sign changes.
    constants = _fft([kernel[j::m] for j in range(m)]+[[0]*size]*m, (1 << len(scratch))-1)
    products = [_convolve(circuit, a, b, carry, unary, scratch)
                for a, b in zip(charged, constants)]
    rows = _transform(circuit, products, carry, inverse=True)
    result = [None]*n
    for j in range(m):
        for i, target in enumerate(rows[j]):
            # Fold Y times the high half into the low. Only the first
            # entry wraps and needs subtraction, the literal inverse adder.
            start = len(circuit.gates)
            _add_mod(circuit, rows[m+j][i-1], target, carry)
            if i == 0:
                circuit.gates[start:] = [g.inverse() for g in reversed(circuit.gates[start:])]
            result[j+m*i] = target
    return result


def emit_convolution(circuit, words, kernel, width):
    """Emit the scaled convolution for small gate-level verification.

    Supply disjoint, sign-extended charge words and a public integer
    kernel. The charge input wires become part of the transform. Undo
    the full trace after read-only use to restore them.
    """
    n = len(words)
    if (n < 4 or n & (n-1) or len(kernel) != n or width < 1
            or len({bit for row in words for bit in row}) != n*len(words[0])
            or any(len(row) != 2+sum(_log(m) for m, _ in _decompose(n)) for row in words)):
        raise ValueError("need distinct padded charge words and a power-of-two kernel")
    carry, = circuit.allocate(1)
    return tuple(_convolve(circuit, words, kernel, carry, circuit.allocate(16),
                           circuit.allocate(width)))
