"""Phase lookup for finite Young QFTs, with coherent use and measured erasure.

Adapted from C. Sünderhauf, arXiv:2612.24817, Eqs. (3)-(6). Both one-hot
address banks survive until the answer is erased. This makes the correction
for *any* X-basis readout a CZ network between the banks. The source address
must be unchanged. The ordinary gate IR emits the forward operation and a
branch of the correction, with temporary ANDs represented by CCXs.
"""
from dataclasses import dataclass
from functools import lru_cache

from .reversible_gate_ir import BooleanBuilder


def _rotation_ts(height):
    # For a single row the column bank supplies the answer by CNOTs.
    return height + 2 - height % 2 if height > 1 else 0


@dataclass(frozen=True)
class Price:
    cut: int
    ands: int
    rotations: int

    @property
    def toffoli(self):
        # Round up separately on each invocation.
        return self.ands+(self.rotations+3)//4


@lru_cache(maxsize=65536)
def price(bound, width, axial=False):
    """Price a table indexed by 0..bound. None if there is no split.

    For b-bit turns rounded from asin(1/r)/(2*pi) we can bound the number
    of varying rows separately for each output bit. General signed tables
    can use the price with axial=False, regardless of their entries.
    """
    if bound < 0 or width < 1:
        raise ValueError("invalid table")
    return min((split_price(bound, width, c, axial)
                for c in range(1, bound.bit_length())),
               key=lambda p: p.toffoli, default=None)


def split_price(bound, width, cut, axial=False):
    cols, rows = 1 << cut, (bound >> cut)+1
    # Count all internal nodes of both pruned decoders, including the
    # Clifford root split. All but the final high row are complete.
    ands = cols+rows-2
    if axial:
        # asin(x) <= pi*x/2. A nonzero bit j implies r <= 2^(b-1-j).
        # One extra row includes all constant contributions.
        n = min(width-1, bound.bit_length()-1)
        rotations = (width-1-n)*_rotation_ts(rows)
        rotations += sum(_rotation_ts(min(rows, 2+((1 << a) >> cut)))
                         for a in range(1, n+1))
    else:
        rotations = width*_rotation_ts(rows)
    return Price(cut, ands, rotations)


def _unary(builder, bits, size):
    """Full one-hot decoder on the physical space, including unused addresses."""
    out = [None]*size

    def visit(offset, n, flag):
        if n == 1:
            out[offset] = flag
            return
        top = (n-1).bit_length()-1
        hi = builder.band(flag, bits[top])
        visit(offset, 1 << top, builder.bxor(flag, hi))
        visit(offset+(1 << top), n-(1 << top), hi)

    visit(0, size, 1)
    return tuple(out)


def _lane(c, dest, high, low, rows):
    """Load one Boolean output bit from masks on the low one-hot bank."""
    mask = (1 << len(low))-1
    varied = [i for i, row in enumerate(rows) if row not in (0, mask)]
    if not varied:
        for flag, row in zip(high, rows, strict=True):
            if row:
                c.xor_into(flag, dest)
        return
    # First generate the nonconstant rows, all others using the same
    # dummy zero. A CNOT from each constant-one flag restores those bits.
    values = [rows[i] for i in varied]
    if len(varied) != len(rows):
        values.append(0)
    height = len(values)
    c.h(dest)
    # T and S include a fixed phase relative to the desired Rz. Replacing
    # T by X T† X keeps its rotation but negates that phase (likewise S).
    # Cancel the total phase, including for odd numbers of S rotations.
    flips = {c.t: _rotation_ts(height)//2+height % 2, c.s: height//2}

    def signed(gate, flags, negate):
        """Conjugate S or T by the parity of a subset of one-hot flags."""
        if flips[gate]:
            flips[gate] -= 1
            gate = c.tdg if gate == c.t else c.sdg
            negate = not negate
        if negate:
            c.x(dest)
        for flag in flags:
            c.xor_into(flag, dest)
        gate(dest)
        for flag in flags:
            c.xor_into(flag, dest)
        if negate:
            c.x(dest)

    # In units of pi/4 the initial offset is [2,0,2,...] for even
    # height and [1,-1,1,...] for odd height. Implement the former
    # as 1 + (-1)^row, then add the signed terms of Eq. (6).
    if height % 2 == 0:
        signed(c.t, (), False)
    odd = [high[i] for j, i in enumerate(varied) if j % 2]
    if len(varied) < len(rows) and len(varied) % 2:
        odd.extend(high[i] for i, v in enumerate(rows) if v in (0, mask))
    signed(c.t, odd, False)
    for j, left in enumerate(values):
        right = values[(j+1) % height]
        # Signs of T and S depend on low column and on whether the
        # selected row is after j. Prefix indicator costs only CNOTs.
        after = [high[i] for i in varied[:j+1]] if j+1 < height else []
        tm = sm = 0
        for a in range(len(low)):
            x, y = (left >> a) & 1, (right >> a) & 1
            z = 2*(x-y)+(-1)**(j+1) if j+1 < height else 2*(x+y)-1
            tm |= int(z in (-3, 1)) << a
            sm |= int(z < 0) << a
        for gate, word in ((c.t, tm), (c.s, sm)):
            bits = [bit for a, bit in enumerate(low) if word >> a & 1]
            signed(gate, after+bits, j+1 < height)
    assert not any(flips.values())
    c.h(dest)
    c.s(dest)
    for flag, row in zip(high, rows, strict=True):
        if row == mask:
            c.xor_into(flag, dest)


@dataclass
class Read:
    builder: BooleanBuilder
    high: tuple
    low: tuple
    table: tuple
    targets: tuple

    def correct(self, outcome):
        """Append the CZs for X-measurement outcome, then close the decoders.

        X measurement and resetting the measured outputs themselves are
        outside this unitary IR. No signal register is measured.
        """
        if not 0 <= outcome < 1 << len(self.targets):
            raise ValueError("invalid outcome")
        c = self.builder.circuit
        for i, row in enumerate(self.high):
            for j, col in enumerate(self.low):
                if (self.table[i*len(self.low)+j] & outcome).bit_count() % 2:
                    c.h(col)
                    c.cx(row, col)
                    c.h(col)
        self.builder.uncompute()


def emit(c, address, targets, words, cut):
    """Write a classical table into clean targets. Return retained address banks."""
    bound = len(words)-1
    if not 1 <= cut < len(address) == bound.bit_length():
        raise ValueError("a nontrivial split and minimal address width are required")
    if not all(0 <= word < 1 << len(targets) for word in words):
        raise ValueError("table entry out of range")
    builder = BooleanBuilder(c)
    low = _unary(builder, address[:cut], 1 << cut)
    high = _unary(builder, address[cut:], 1+(bound >> cut))
    table = tuple(words)+(0,)*(len(low)*len(high)-len(words))
    for j, target in enumerate(targets):
        rows = [sum(((table[i*len(low)+a] >> j) & 1) << a for a in range(len(low)))
                for i in range(len(high))]
        _lane(c, target, high, low, rows)
    return Read(builder, high, low, table, targets)
