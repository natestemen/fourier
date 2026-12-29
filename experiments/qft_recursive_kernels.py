"""Finite local charges for the recursive schedule. No recursive calls here.

The two choices implement the same local maps with different arithmetic,
routing, and space use. See data/qft_recursive/README.md for constants.
"""
from dataclasses import dataclass
from functools import lru_cache

from . import exterior_resources, qft_d5_cost as d5, qft_table_tradeoff as tabs
from . import qft_walk_tradeoff as walk
from .direct_qft_precision_schedule import ceil_log2
from .qft_recursive_plan import ceil_div


@dataclass(frozen=True)
class Fee:
    gates: int = 0
    t: int = 0
    two: int = 0
    bits: int = 0

    def __add__(self, other):
        return Fee(self.gates+other.gates, self.t+other.t, self.two+other.two,
                   max(self.bits, other.bits))

    def __rmul__(self, n):
        return Fee(n*self.gates, n*self.t, n*self.two, self.bits) if n else Fee()


def logic(gates, bits=0):
    """Ordinary CCX-equivalent construction allowance including local wiring."""
    return Fee(gates, 7*gates, 32*gates, bits)


def measured(gates):
    return Fee(gates, 4*gates, 32*gates)


@lru_cache(maxsize=4096)
def join(records, width):
    """Stable key sort, propagate and return. Width includes keys and tags."""
    levels = (records-1).bit_length()
    size = 1 << levels
    swaps = size*levels*(levels+1)//4
    # Two comparisons plus two Fredkins per bit, with room for tag logic.
    return (6*swaps+32*size)*width


@lru_cache(maxsize=4096)
def route(bank, events, request, width):
    """Grouped time bisection. Descend with the entire gathered parent prefix."""
    if not events:
        return 0
    bank = max(bank, request)
    group = 1 << ((bank//request).bit_length()-1)
    per_group = 0
    active, span = bank, group
    while span:
        # Interval expansion, deduplication, gather, payload return and cleanup.
        rows = span*request
        per_group += group//span * 8*join(active+rows, width)
        active, span = rows, span//2
    return ceil_div(events, group)*per_group


def action_controls(call, terminal, paper):
    """Exact permutation bits are unchanged through both switches and their cleanup."""
    b, s = call.b, call.area.bit_length()+2
    if b == 1 or call.op != "P":
        return Fee()
    if terminal:
        # Convert and undo a one-line permutation for the adjacent ladder.
        return logic(12*s*b*b)
    size = b+(b % 2)
    # Inverse permutation, s*t, doubling of jump and minimum, two subwords.
    rounds = b.bit_length()
    network = (rounds+6)*join(2*size, 7*s)+64*size*s*(rounds+1)
    # A read-only all-pairs scan can implement each join at small sizes.
    scan = (rounds+6)*size*(size*6+16)*s
    return measured(network if paper else min(network, scan))


@lru_cache(maxsize=8192)
def generator(area, precision, paper):
    """One adjacent Young reflection, including its rank test and inverse work."""
    d = (2*area+2).bit_length()
    if paper == "d5_atan":
        return logic(d5.rotation_work(2*d+4, precision, precision+4, True)+32*d, precision+4)
    if paper:
        # Two roots and vectoring CORDIC on a guarded squared gap.
        return logic(48*(2*d+2*precision+16)**2, precision)
    table = tabs._read(area-1, precision+1)
    return (Fee(table.toffoli, table.t, table.two_qubit)
            + logic(12*d+4*precision+24, precision))


@lru_cache(maxsize=4096)
def _moments(k, d, p):
    """Exact integer moments, common-denominator log and 16p-term exponential."""
    # Common numerator lengths, including products of denominators.
    log_width = 16*p*(d+(2*p).bit_length()+6)
    exp_width = 32*p*(p+(16*p).bit_length()+4)
    # Schoolbook product or division with a fresh output, then reverse.
    def arithmetic(width):
        return 12*width**2

    # Two signed offsets in each direction at each dyadic width.
    # 2k padded nodes, one sorted join per moment and offset.
    boxes = 4*d*(p+1)*(join(4*k, log_width+4*d+8)
                       + 2*k*24*arithmetic(log_width))
    exponentials = 2*k*16*p*8*arithmetic(exp_width)
    return 2*(boxes+exponentials)


@lru_cache(maxsize=8192)
def series(k, d, tolerance, deletion, short=False):
    """Paper kernel, both star and square geometries, including mass erasure."""
    spec = exterior_resources.precision(k, d, tolerance)
    p, b = spec.order, spec.angle_bits
    kick = max(b+4, ceil_log2(4/spec.synthesis_per_slot))
    w = spec.mass_bits+2*d+k.bit_length()+2
    # Probability arithmetic, two roots, CORDIC, controlled gradient add.
    rotation = 64*(2*w+2*kick+16)**2
    mass = _moments(k, d, p)
    if short:
        mass += d5.exp_short(k, d, p, spec.mass_bits)-d5.exp_legacy(k, p)
    if deletion:
        return logic(mass+2*k*(rotation+64*w), kick)
    # Every label prefix query is batched across all k particle slots.
    read = join(k*(d+2), w+4*d+16)
    level = 8*read+k*(rotation+128*w)
    layers = (4*spec.rounds+2)*(d+2)
    wedge = 32*(k.bit_length()+1)*join(4*k, 8*d+16)
    return logic(mass+layers*level+wedge, kick)+uniform(2*k*k.bit_length(), d, kick)


@lru_cache(maxsize=8192)
def finite_kernel(k, d, tolerance, deletion):
    """Public-gap log tables at all addresses, independent of area tail bounds."""
    if deletion:
        b = max(16, ceil_log2(1/tolerance))
        sample = tabs._sampler(k, d, b)
        use = Fee(sample.toffoli, sample.t, sample.two_qubit)
        bits = b+tabs.GUARD
    else:
        b = max(16, k.bit_length()+6, ceil_log2(walk.error_coefficient(k, d)/tolerance))
        part = walk.cost(k, d, k, b)
        use = Fee(part.toffoli, part.t_count, part.two_qubit, b)
        bits = b
    # Padded known alternation y,x or x,y. Pair order fixes the gap sign.
    # The square case uses i<j in place of i<=j on the star's finite pairs.
    size = 2*k
    exp = (4*d+4).bit_length()
    width = bits+(size-1).bit_length()+3+exp
    pair = tabs._pair((1 << d)-1, width, exp, 2, True)
    table = (size*(size-1)//2)*Fee(pair.toffoli, pair.t, pair.two_qubit)
    # Retain both signs' sums, even when only x is needed. Include the
    # public strip-size offset, rounding, active masks and their cleanup.
    table += logic(32*k*(width+d))
    if not deletion:
        # Wedge pair: two signed permutations, rank recovery and inverse.
        w = k.bit_length()
        table += logic(64*w*k*k+2*k*w*(4*b+12*w+32), b)
    return table+use


def kernel(k, d, tol, paper, deletion=False):
    if paper == "series_short":
        return series(k, d, tol, deletion, short=True)
    if paper in d5.MODES:
        parts = d5.components(k, d, tol, deletion, paper, join)
        body = logic(parts.gates, parts.kick)
        if not deletion:
            body += uniform(2*k*k.bit_length(), d, parts.kick)
        return body
    return (series if paper else finite_kernel)(k, d, tol, deletion)


def uniform(count, d, bits):
    """Public rotations for rank digit trees including live prefix tests."""
    return Fee(count*(8*d+4*bits+24), count*(7*(8*d+4*bits+24)+2),
               count*32*(8*d+4*bits+24), bits) if count else Fee()


def conversion(k, d, paper):
    """One cell's reversible encoding, reconstruction, moves and phase scans."""
    network = 32*join(8*k, 12*d)
    dense = 512*k*k*d+128*k*d
    return logic(network if paper else min(network, dense))


def strip_step(k, d, tol, paper):
    """Deletion with site/row update and sign, one output slot and inverse lookup."""
    return kernel(k, d, tol, paper, True)+logic(256*k*d)


def benes_pad(b, area, paper):
    """Complete skew endpoints, add first-row fixed points, recover and erase."""
    s = area.bit_length()+2
    return logic(16*join(4*b, 8*s) if paper else 128*s*b*b)
