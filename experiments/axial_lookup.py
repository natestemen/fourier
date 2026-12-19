"""Sensitivity check using exact public angle words for bounded axial gaps.

Evaluate the same normalized CORDIC offline. Apply the grouped lookup
to every Young generator, both standalone and inside a finite grid.
"""
from dataclasses import dataclass, replace
from functools import lru_cache
from math import isqrt

from .direct_clifford_cost import kickback_cost
from .exterior_angles import _angles
from .gap_logs import lookup, read_constants
from .normalized_angles import _guard, best_rotation


@lru_cache(maxsize=262144)
def angle(gap, bits):
    """Exact integer CORDIC recurrence for (1, gap**2), using both roots."""
    if gap <= 1:
        return 0
    g = _guard(bits)
    shift = g+1-gap.bit_length()
    if shift < 0:
        raise ValueError("gap too large for the normalized word")
    x, y = 1 << shift, isqrt((gap*gap-1) << (2*shift))
    z = 0
    for j, increment in enumerate(_angles(bits+3, g)):
        direction = -1 if y < 0 else 1
        z += direction*increment
        x, y = x+direction*(y >> j), y-direction*(x >> j)
    return max(0, min(1 << bits, (z+(1 << (g-bits-1))) >> (g-bits)))


def emit(c, distance, v, bits, *, relative=False):
    return read_constants(c, distance, v-1, bits+1, lambda z: angle(z, bits), relative)


@lru_cache(maxsize=16384)
def read_cost(v, bits, relative=False):
    """Literal forward read after eliminating zero parity masks."""
    if v < 2:
        raise ValueError("a pair needs at least two boxes")
    cap = v-1
    cfg = lookup(cap, bits+1, relative)
    size = 1 << (cap.bit_length()-cfg.high)
    missing = 0
    for start in range(0, v, size):
        for base in range(start, min(start+size, v), cfg.group):
            # For one row and group, a bit needs a CX exactly if its
            # parity mask is nonempty, equivalently it occurs in the OR.
            mask = 0
            for gap in range(base, min(base+cfg.group, start+size, v)):
                mask |= angle(gap, bits)
            missing += bits+1-mask.bit_count()
    return replace(cfg.gates, cx=cfg.gates.cx-missing)


def price(v, bits, relative=False):
    """Literal read, controlled kickback and erasure, excluding the sign."""
    counts = read_cost(v, bits, relative)
    fwd = counts.relative_total if relative else counts.total
    return 2*fwd+kickback_cost(bits).total


@dataclass(frozen=True)
class Generator:
    rotations: int
    total: int
    table: bool


@lru_cache(maxsize=16384)
def generator(v, s, bits, relative=False, tables=False):
    """Cheapest enabled axial rotation under the chosen compiler policy."""
    cost = best_rotation(2*s, bits, unit_numerator=True, relative=relative).total
    ordinary = Generator(cost, cost+200*s*s+5000*s, False)
    if not tables or v < 2 or (v-1).bit_length() > _guard(bits)+1:
        return ordinary
    # At least the per-word high selections and the unary decoders occur.
    bound = lookup(v-1, bits+1, relative).gates.ccx*(9 if relative else 15)
    if 2*bound >= cost+200*s*s:
        return ordinary
    tab = price(v, bits, relative)
    return min(ordinary, Generator(tab, tab+5000*s, True), key=lambda x: x.total)


def reprice(core, s, relative=False, tables=False):
    if not tables or core.degree == 1:
        return core
    gen = generator(core.degree, s, core.angle_bits, relative, tables)
    return replace(core, generator_rotation_gates=gen.rotations*core.generator_calls,
                   generators=gen.total*core.generator_calls)
