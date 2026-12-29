"""Fused dyadic particle reflections with grouped comparison coins.

Run as a module for the archived operator-error layouts. These are analytical
walk-only construction budgets. See docs/qft/compiler/walk-tradeoff.md.
"""
import csv
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import lru_cache
from math import isqrt

from . import uniform_particle as up
from .exterior_compiler import _scale


def plan(k, d):
    """Use the smallest t with 3(2t+1) >= 8 sqrt(k)."""
    base = up.plan(k, d)
    return replace(base, rounds=(isqrt(64*k-1)+3)//6)


def _widths(cfg, b):
    digits, _ = up._widths(cfg, b)
    groups = (digits+3)//4
    return digits, groups, b+(2*groups+8).bit_length()


def error_coefficient(k, d):
    """Clean arithmetic error in units of 2**(-b), including both wedges."""
    cfg = plan(k, d)
    return k*((2*cfg.rounds+1)*(8+cfg.rank_bits)+3*k.bit_length())


def code(gap):
    up._positive(gap)
    h = gap.bit_length()-1
    mantissa = (gap << 3) >> h
    return h, (mantissa**64).bit_length()-1-3*64


def proposal(cfg, b, x, xl, y, yl=0):
    """Active rows for one column. The star uses y=None, yl=0."""
    digits, _, _ = _widths(cfg, b)
    L = cfg.proposal_bits
    if not 0 < len(x) <= cfg.capacity or len(x) != len(xl):
        raise ValueError("invalid active count or log list")
    if y is None and yl:
        raise ValueError("the star log is zero")
    coords = tuple(x)+(() if y is None else (y,))
    if any(not 0 <= v < 1 << cfg.bits for v in coords):
        raise ValueError("invalid coordinate")
    rows = []
    for coord, log in zip(x, xl, strict=True):
        gap = 1 if y is None else coord-y
        h, sigma = code(abs(gap))
        z = (log >> (b-5))+(yl >> (b-5))-64*h-sigma-14
        power = max(0, L+(z >> 5))
        delta = ((48+32*(power+2*h-L)+sigma) << (b-5))-log-yl
        if not 0 <= delta < 1 << digits:
            raise ValueError("correction outside the arithmetic promise")
        rows.append(up.Row(gap, h, sigma, power, delta))
    if sum(row.width for row in rows) >= 1 << L:
        raise ValueError("proposal overflow")
    return tuple(rows)


@lru_cache(maxsize=256)
def _constant(k, t, R):
    f = R+k.bit_length()+8
    sq = _scale(1, t, f)
    power = isqrt(1 << (2*f+3))
    return min((1 << R)-1, isqrt(k*sq*power) >> (f-R))


@lru_cache(maxsize=8192)
def _group_word(digit, shift, R):
    """Floor the product of up to four public factors, each with guard bits."""
    value = 1
    count = digit.bit_count()
    if not count:
        return 1 << R
    for i in range(4):
        if digit >> i & 1:
            value *= up._power_word(shift+i, R+5)
    return value >> (count*(R+5)-R)


def correction(cfg, b, row):
    """Exact success fraction of the grouped coins."""
    _, groups, R = _widths(cfg, b)
    gap = abs(row.signed_gap)
    numerator = up._root(1 << (64*R+row.sigma), 6) << row.leading
    accepted = (numerator+gap-1)//gap
    accepted *= _constant(cfg.capacity, cfg.rounds, R)
    for i in range(groups):
        accepted *= _group_word(row.delta >> (4*i) & 15, 4*i-b-1, R)
    return Fraction(accepted, 1 << ((groups+2)*R))


def schedule(rounds, *, fused=True):
    """Logical events before the rank swap. L keeps x, R keeps y."""
    up._positive(rounds)
    for i in range(rounds+1):
        if not fused or i == 0:
            yield "open_y"
        yield "rank"
        yield "open_x"
        yield "correct"
        yield "close_y"
        if not fused:
            yield "close_x"
        yield "inverse_L"
        if i == rounds:
            if fused:
                yield "close_x"
            return
        yield "phase_L"
        yield "L"
        yield "open_y"
        if not fused:
            yield "open_x"
        yield "inverse_correct"
        yield "close_x"
        yield "inverse_rank"
        if not fused:
            yield "close_y"
        yield "phase_R"


@dataclass(frozen=True)
class _Tape:
    """Forward Boolean evaluation into fresh wires, before cleanup."""
    ands: int
    cx: int = 0

    def __add__(self, other):
        return _Tape(self.ands+other.ands, self.cx+other.cx)

    def __rmul__(self, n):
        return _Tape(n*self.ands, n*self.cx)

    @property
    def space(self):
        return self.ands+self.cx


def _add(w):
    # Carry via majority, one AND. Complements cost no two-qubit gates.
    return _Tape(w, 9*w+1)


def _decode(w):
    leaves = (1 << w)-1
    return _Tape(leaves, leaves)


def _read(k, r, w):
    # Private products, then parity into the selected word.
    return _decode(r)+_Tape(k*w, k*w)


@dataclass(frozen=True)
class Budget:
    rounds: int
    coins: int
    # Forward AND counts, summed over all calls and slots.
    columns: int
    rows: int
    launches: int
    reflections: int
    adders: int
    exact_ccx: int
    controlled_h: int
    toffoli: int
    t_count: int
    two_qubit: int
    qubits: int


@lru_cache(maxsize=8192)
def cost(k, d, particles, angle_bits, *, measured=True, fused=True):
    """Upper estimates per tick, serial scratch reuse. Excludes shared gradient."""
    cfg = plan(k, d)
    up._positive(particles)
    if particles > k:
        raise ValueError("too many slots")
    b = angle_bits
    N, groups, R = _widths(cfg, b)
    Q = (groups+2)*R
    t, r, L = cfg.rounds, cfg.rank_bits, cfg.proposal_bits
    f, l, e = k.bit_length(), L.bit_length(), (4*d+4).bit_length()
    j = max(1, (d-1).bit_length())
    u = 6+(L+8*d+12).bit_length()

    # Reuse the source and its entire CDF through R-dagger, phase, R.
    # For a valid star layout the sign follows from the two ranks.
    # Row i with i<=j complements both coordinates before subtraction.
    gap = _add(d)+_Tape(d, 6*d)  # mask to one at the star
    lead = _Tape(4*d, (10+j)*d)+_decode(3)+_Tape(0, 8*6)
    weight = 2*_add(u)+_Tape(l, l)+_decode(l)+_add(L+1)
    # Live mask is the root of the unary width decoder.
    scan = k*(_add(f)+gap+lead+weight)
    column = _read(k, r, d+b+e)+_Tape(0, 2*k)+_add(u)+scan
    # Reuse just the x fields through L-dagger, phase, L.
    row = _read(k, r, d+b+e)

    # Costs that remain per launch, including both launch orientations.
    cdf = k*(_add(L+1)+_Tape(1, 2))
    start = _read(k, r, L+l)+_Tape(L, L)+L*(_add(l)+_Tape(1))
    # Recompute the selected gap/code from the two small records.
    selected = gap+lead+_add(r)
    delta = 4*_add(N+2)
    bound = _decode(6)+_Tape(0, 64*(R+1))+_Tape(j*(R+d+1), 3*j*(R+d+1))
    ratio = d*(_Tape(R)+_add(R))+_add(R+d+1)
    factors = groups*(_decode(4)+_Tape(0, 16*(R+1))+_add(R+1))
    correction = selected+delta+bound+ratio+factors+_add(R+1)+_Tape(groups+2)
    controls = 10*_add(f)+_Tape(32, 96)
    public = r*(2*_add(r)+_Tape(4, 32))
    launch = cdf+start+correction+controls+public

    zero = _Tape(r+L+4+Q)
    reflect = 2*t*zero+_add(f)
    uses = 2*t+1
    visits = t+1 if fused else uses
    work = visits*(column+row)+uses*launch+reflect
    erase = 1 if measured else 2
    # Only non-balanced splits need a gradient kick. With a public
    # angle the enabled addend is written by CNOTs. Use the same clean
    # carry ladder for the offset subtraction and the gradient additions.
    kicks = k.bit_count()-1
    adders = uses*(L-1+kicks*(b+1))
    kick_cx = 12*(b+2)+2*(b+1)+2*(b+3)
    exact = r  # final Fredkins
    ch = uses*(2*L+r)
    signal_cx = uses*(k*r+12*L+kicks*kick_cx+16)+2*r
    work += _Tape(adders)
    cx = 2*work.cx+(4 if measured else 6)*work.ands+6*exact+signal_cx+ch
    ts = 4*erase*work.ands+7*exact+2*ch
    # Reserve each signal separately and reuse the work serially.
    p = particles
    qubits = (column.space+row.space+launch.space+zero.space+_add(f).space
              +p*(Q+L+2*r+4)+16*(N+d+R+f+1))
    return Budget(t, Q, p*visits*column.ands, p*visits*row.ands,
                  p*uses*launch.ands, p*reflect.ands, p*adders, p*exact, p*ch,
                  p*(erase*work.ands+exact), p*ts, p*cx, qubits)


def benchmark():
    """Use the same public caps, widths and clocks as published.csv."""
    from . import seed_walk_cost as sw
    from .compare_qft import DATA, EPSILONS

    with (DATA / "published.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            n, m, p, ticks = (int(row[key]) for key in ("n", "chunks", "block", "ticks"))
            sides = [sw.limits(n, m, p, int(row["moves"]), side) for side in (False, True)]
            assert ticks == sum(side.pulses for side in sides)
            grid = replace(sw.compare(n, m), cells=sum(side.cells for side in sides))
            c = sw.precision(grid, EPSILONS["published"])
            args = c.mode_cap, c.bits, p, c.angle_bits
            new = cost(*args)
            yield dict(n=n, angle_bits=c.angle_bits, old=int(row["uniform_walks_ccx"]),
                       coherent=ticks*cost(*args, measured=False).toffoli,
                       unfused=ticks*cost(*args, fused=False).toffoli,
                       toffoli=ticks*new.toffoli, controlled_h=ticks*new.controlled_h,
                       t_count=ticks*new.t_count,
                       two_qubit=ticks*new.two_qubit, qubits=new.qubits)


if __name__ == "__main__":
    import sys

    rows = list(benchmark())
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
