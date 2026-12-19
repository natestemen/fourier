"""Finite-mode particle walk using integer log masses and uniform coins.

Every computed probability rotation of the adjacent walk is replaced by
a dyadic proposal, comparisons and shared-label overlap. See
docs/qft/compiler/uniform-particle.md for the circuit and the scope of the
gate estimate. The numerical evaluator uses integer arithmetic until
taking the square roots of the overlap probabilities.
"""
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import isqrt, pi, sin, sqrt

from .direct_clifford_cost import kickback_cost
from .exterior_compiler import _scale


@dataclass(frozen=True)
class Plan:
    capacity: int
    bits: int
    rounds: int
    rank_bits: int
    proposal_bits: int

    @property
    def scale(self):
        return sin(pi/(4*self.rounds+2))

    @property
    def per_particle(self):
        """Computed probability rotations."""
        return 0

    @property
    def public_per_particle(self):
        return (2*self.rounds+1)*self.rank_bits


def _positive(*args):
    if any(type(i) is not int or i <= 0 for i in args):
        raise ValueError("positive integer capacities required")


def plan(k, d):
    _positive(k, d)
    # Smallest t with 14t + 7 >= 17 sqrt(K).
    t = (isqrt(17**2*k-1)+7)//14
    r = (k-1).bit_length()
    return Plan(k, d, t, r, r+5)


@dataclass(frozen=True)
class Precision:
    angle_bits: int
    slots: int
    synthesis_per_slot: Fraction
    arithmetic: Fraction


def precision(k, d, error):
    cfg = plan(k, d)
    xi = Fraction(error)
    if not 0 < xi <= Fraction(1, 2):
        raise ValueError("invalid exterior error budget")
    r, t, f = cfg.rank_bits, cfg.rounds, k.bit_length()
    coefficient = k*((2*t+1)*(12+3*r)+3*f)
    goal = 2*coefficient/xi
    b = max(16, r+6, ((goal.numerator-1)//goal.denominator).bit_length())
    slots = k*(b+1)*(cfg.public_per_particle+2*f)
    return Precision(b, slots, xi/(2*slots), Fraction(coefficient, 1 << b))


@dataclass(frozen=True)
class Cost:
    rotations: int
    proposal: int
    reads: int
    correction: int
    controls: int
    reflections: int

    @property
    def logic(self):
        return self.proposal+self.reads+self.correction+self.controls+self.reflections

    @property
    def total(self):
        return self.rotations+self.logic


def _widths(cfg, b):
    _positive(b)
    if b < max(16, cfg.rank_bits+6):
        raise ValueError("insufficient log precision")
    d = cfg.bits
    # Binary digits for the nonnegative log correction, including b+1
    # fractional bits, then the common comparison precision.
    terms = b+1+(3*d+4).bit_length()
    return terms, b+(2*terms+8).bit_length()


@lru_cache(maxsize=8192)
def cost(k, d, particles, angle_bits, *, relative=False):
    """One tick of padded slots. Excludes log table, wedges and geometry."""
    cfg = plan(k, d)
    _positive(particles)
    if particles > k:
        raise ValueError("too many particle slots")
    b, p, t = angle_bits, particles, cfg.rounds
    r, L = cfg.rank_bits, cfg.proposal_bits
    f, l, e = k.bit_length(), L.bit_length(), (4*d+4).bit_length()
    j = max(1, (d-1).bit_length())
    u = 6+(L+8*d+12).bit_length()
    terms, R = _widths(cfg, b)
    q = (terms+2)*R
    launches = (2*t+1)*p
    # Only compute/use/adjoint subcircuits can use the nine-gate CCX.
    cc = 9 if relative else 15

    def add(w):
        return (cc+9)*w+1

    def mux(w):
        return (cc+3)*w

    def decoder(width):
        return (1+cc)*(1 << width)

    # One lookup of y, then a lookup of the selected x and its row fields.
    source = decoder(r) + k*cc*(d+b+e)
    target = decoder(r) + k*cc*(L+l+b+e+d+j+6+1)
    reads = 2*(source+target)
    # Use the first nonzero bit for the exponent, and the next five
    # bits for the mantissa, then a public 32-entry table of six bits.
    gap = 2*add(d)+2*mux(d)
    lead = d*(cc+8+j+5*cc)
    code = decoder(5)+32*6
    weight = 2*add(u)+cc*l+decoder(l)+cc*(L+1)
    prefix = add(f)+f+add(L+1)
    row = gap+lead+code+weight+prefix
    # XOR into rank and overflow, then reverse the threshold tape.
    thresholds = k*(add(L+1)+cc+2+r)+40
    # In-place subtraction, conditional H gates and the initial Hs.
    erase = 2*(cc*L+L*(add(l)+l+cc))+(34+2*13)*L
    proposal = 2*(k*row+thresholds+add(u)+u)+erase

    # Correction probabilities by a product of coin tests with one
    # variable denominator. All powers of two are public constants.
    delta = 4*add(terms+2)+2*(terms+2)
    bound = decoder(6)+64*(R+1)+j*mux(R+d+1)
    ratio = d*(cc*R+add(R))+add(R+d+1)
    factors = (terms+1)*(add(R)+R+cc+4)+(terms+2)*cc
    correction = 2*(delta+bound+ratio+factors)+2*q
    # Live count, L/R private failures, star/default tests, rank writes
    # and sign. Public uniform K uses one kickback per bit.
    controls = 2*(10*(add(f)+f)+32*(cc+3)
                  + r*(2*(add(r)+r)+2*(b+1)+32))+160
    reflection = 2*t*(32*(r+L+4+q)+8)+17*r+2*(25*f+1)
    return Cost(p*cfg.public_per_particle*kickback_cost(b).total,
                launches*proposal, launches*reads, launches*correction,
                launches*controls, p*reflection)


def _code(gap):
    """Return h, sigma with h + sigma/64 <= log2(gap)."""
    _positive(gap)
    h = gap.bit_length()-1
    mantissa = (gap << 5) >> h
    sigma = (mantissa**64).bit_length()-1-5*64
    return h, sigma


@dataclass(frozen=True)
class Row:
    """Fields needed for one active row of a source column."""
    signed_gap: int
    leading: int
    sigma: int
    power: int
    delta: int

    @property
    def width(self):
        return 1 << self.power


def proposal(cfg, b, x, xl, y, yl=0):
    """Integer CDF widths for one active column. Use y=None for the star.

    xl and yl are logs of squared masses in units of 2^(-b). Supply
    exactly the active x rows. Charges and labels beyond these rows are
    omitted. Invalid geometries are outside the contract of this model.
    """
    terms, _ = _widths(cfg, b)
    L = cfg.proposal_bits
    if not 0 < len(x) <= cfg.capacity or len(x) != len(xl):
        raise ValueError("invalid active count or log list")
    if y is None and yl:
        raise ValueError("the star log is zero")
    if any(not 0 <= v < 1 << cfg.bits for v in tuple(x)+(() if y is None else (y,))):
        raise ValueError("invalid coordinates")
    rows = []
    for coord, log in zip(x, xl):
        gap = 1 if y is None else coord-y
        h, sigma = _code(abs(gap))
        z = (log >> (b-5))+(yl >> (b-5))-64*h-sigma-6
        power = max(0, L+(z >> 5))
        # 2^(b+1) * (5/4 - log - yl - L + power + 2h + sigma/32)/2
        delta = (40+32*(power+2*h-L)+sigma) * (1 << (b-5))-log-yl
        if not 0 <= delta < 1 << terms:
            raise ValueError("log correction outside the signed arithmetic promise")
        rows.append(Row(gap, h, sigma, power, delta))
    if sum(row.width for row in rows) > (1 << L):
        raise ValueError("proposal overflow")
    return tuple(rows)


def decode(rows, coin):
    """The initial CDF lookup and offset removal, before the final Hs."""
    if type(coin) is not int or coin < 0:
        raise ValueError("negative or noninteger coin")
    start = 0
    for i, row in enumerate(rows):
        if coin < start+row.width:
            return i, coin-start
        start += row.width
    return None, coin


def _root(x, steps):
    for _ in range(steps):
        x = isqrt(x)
    return x


@lru_cache(maxsize=512)
def _scale_word(k, t, R):
    # Square the desired constant. Its two factors are s^2 and K*2^(5/4).
    f = R+k.bit_length()+8
    sq = _scale(1, t, f)
    power = _root(1 << (4*f+5), 2)
    return min((1 << R)-1, isqrt(k*sq*power) >> (f-R))


@lru_cache(maxsize=4096)
def _power_word(j, R):
    """Dyadic approximation of 2^(-2^j) on R fractional bits."""
    if j >= 0:
        return (1 << R) >> (1 << j)
    v = 1 << (R+3)
    for _ in range(-j):
        v = isqrt(v << (R+4))
    return v >> 4


def correction(cfg, b, row):
    """Exact accepting fraction on all independent comparator registers."""
    terms, R = _widths(cfg, b)
    one = 1 << R
    # Count the coins for which gap * coin < 2^h floor(2^(R+sigma/64)).
    numerator = _root(1 << (64*R+row.sigma), 6) << row.leading
    gap = abs(row.signed_gap)
    accepted = (numerator+gap-1)//gap
    accepted *= _scale_word(cfg.capacity, cfg.rounds, R)
    for j in range(terms):
        accepted *= _power_word(j-b-1, R) if (row.delta >> j) & 1 else one
    return Fraction(accepted, 1 << ((terms+2)*R))


def overlap(cfg, b, x, y, logs, active):
    """Return the active overlap of the ideal public-uniform launch pair.

    x,y are padded to (K,K-1) for a star or (K,K) for a square.
    The signed log2 table has all x slots followed by all finite y slots.
    Only the outer square roots and conversion to float lose precision.
    """
    k = cfg.capacity
    if (len(x) != k or len(y) not in (k-1, k) or len(logs) != k+len(y)
            or not 0 <= active <= k):
        raise ValueError("invalid public layout")
    star = len(y) < k
    output = [[] for _ in range(active)]
    for j in range(active):
        last = star and j == active-1
        rows = proposal(cfg, b, x[:active], logs[:active],
                        None if last else y[j], 0 if last else logs[k+j])
        for i, row in enumerate(rows):
            probability = row.width/(k << cfg.proposal_bits)
            magnitude = sqrt(probability)*float(correction(cfg, b, row))
            output[i].append(magnitude if row.signed_gap > 0 else -magnitude)
    return tuple(map(tuple, output))
