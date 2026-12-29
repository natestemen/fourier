"""Stream gap logs and sample a signed deletion with one amplification round.

Analytical circuit budgets, with a fixed-point reference for the sampler.
The grid comparison still omits costs outside the named components.
See docs/qft/compiler/table-tradeoff.md for the circuits and error proof.
"""
import csv
import sys
from collections import Counter
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import lru_cache
from types import SimpleNamespace

from . import compare_qft as baseline
from . import gap_logs, normalized_masses as nm, packed_table_cost as pt
from . import seed_walk_cost as sw
from .fast_log_masses import _log_entry
from .stream_masses import _alignment, _limit
from .uniform_particle import _power_word


@dataclass(frozen=True)
class Cost:
    """One local operation, including cleanup. CX counts exclude decompositions."""
    ands: int = 0
    ccx: int = 0
    cx: int = 0
    ch: int = 0
    qubits: int = 0
    # Reserve signals and running sums separately from clean AND ancillas.
    exposed: int = 0

    @property
    def toffoli(self):
        return self.ands + self.ccx

    @property
    def t(self):
        return 4*self.ands + 7*self.ccx + 2*self.ch

    @property
    def two_qubit(self):
        return self.cx + 4*self.ands + 6*self.ccx + self.ch

    def repeat(self, count):
        if count == 0:
            return Cost()
        return Cost(count*self.ands, count*self.ccx, count*self.cx,
                    count*self.ch, self.qubits, self.exposed)

    def then(self, other):
        """Sequential calls with scratch recycling."""
        exposed = max(self.exposed, other.exposed)
        scratch = max(self.qubits-self.exposed, other.qubits-other.exposed)
        return Cost(self.ands + other.ands, self.ccx + other.ccx,
                    self.cx + other.cx, self.ch + other.ch,
                    exposed+scratch, exposed)


@lru_cache(maxsize=65536)
def _read(bound, width):
    """Public table, grouped low parities. Minimize ANDs first, then CX."""
    if bound == 0:
        return Cost(qubits=width)
    a = bound.bit_length()
    candidates = []
    for h in range(a):
        m = 1 << (a-h)
        full, tail = divmod(bound+1, m)
        rows = full + bool(tail)
        marked = rows*width if h else 0
        decoded = m + (1 << h) - 2
        # Same Gray walks as gap_logs, at a fixed maximum group of six.
        g = min(6, m)
        whole, last = divmod(m, g)
        gray = whole*((1 << g)-g-1) + (1 << last)-last-1
        writes = width*(full*((m+g-1)//g)+(tail+g-1)//g)
        scratch = decoded+2+rows*width+marked+bool(h)*width
        candidates.append(Cost(decoded+marked, cx=2*(decoded+gray+writes+marked),
                               qubits=scratch))
    return min(candidates, key=lambda z: (z.ands, z.cx))


def _odd_log(gap, frac):
    """Bit-exact reduction for the scale-invariant public log series."""
    if gap == 0:
        return 0
    shift = (gap & -gap).bit_length()-1
    return _log_entry(gap >> shift, frac) + (shift << frac)


@lru_cache(maxsize=131072)
def _lookup(bound, width, e):
    """Try a direct read and an odd-only table after a trailing-zero scan."""
    a = bound.bit_length()
    shift_bits = a.bit_length()
    # Prefix ORs, binary shift, controlled shift, signed exponent addition.
    work = a + a*shift_bits + e
    odd = _read((bound-1)//2, width)
    reduced = Cost(odd.ands+work, cx=odd.cx+2*(a*(6+4*shift_bits)+11*e),
                   qubits=odd.qubits+4*work+2*width+8)
    direct = _read(bound, width)
    if (direct.ands, direct.cx) <= (reduced.ands, reduced.cx):
        return direct, False
    return reduced, True


def _pair(bound, width, e, endpoints, retain):
    """One unordered pair. The use and its eventual cleanup are both priced."""
    a = bound.bit_length()
    read, _ = _lookup(bound, width, e)
    # Fresh subtractor, pair live AND, mask, and one shared signed lookup.
    ands = 2*a+1+read.ands
    cx = 18*a+read.cx
    scratch = 4*a+3+read.qubits
    if retain:
        # Keep both the gap tape and the out-of-place addition tapes.
        return Cost(ands+endpoints*width, cx=cx+16*endpoints*width,
                    qubits=scratch+endpoints*(2*width+1))
    # A measured ripple into each accumulator, recomputed in reverse order
    # to erase the final table. A single temporary carry bank suffices.
    return Cost(2*(ands+endpoints*width), cx=2*(cx+12*endpoints*width),
                qubits=scratch+width+1)


@lru_cache(maxsize=128)
def _signed_histogram(n, k):
    """Square interlacing order y0,x0,y1,x1,... . Skip y-y pairs."""
    limits = [_limit(n, i) for i in range(2*k)]
    counts = Counter()
    for j in range(2*k):
        right = limits[2*k-1-j]
        for i in range(0 if j % 2 else 1, j, 1 if j % 2 else 2):
            counts[limits[i]+right, (i % 2)+(j % 2)] += 1
    return counts


@lru_cache(maxsize=256)
def _table(n, k, d, bits, star, retain):
    layout = nm.Layout(k, d, bits, star=star)
    if n < 1 or k > n+1 or 2*n >= 1 << d:
        raise ValueError("incompatible grid and coordinate widths")
    count, e = layout.nodes, layout.e
    frac = bits+(count-1).bit_length()+3
    width = frac+e
    rows = count if star else k
    geo = SimpleNamespace(k=k, d=d, nodes=count, star=star, mass=bits+e)
    g, fresh = _alignment(geo, n, not star)
    # Keep measured AND discounts off the in-place alignment switches.
    ccx, cx, ands = 2*g.ccx, 2*g.cx, 0
    scratch = 0
    if star:
        pairs = ((bound, 2, mult) for bound, mult in gap_logs._histogram(n, count).items())
    else:
        pairs = ((bound, ends, mult) for (bound, ends), mult in _signed_histogram(n, k).items())
    for bound, ends, mult in pairs:
        if bound < 2:
            continue
        z = _pair(bound, width, e, ends, retain)
        ands += mult*z.ands
        cx += mult*z.cx
        scratch = scratch+mult*z.qubits if retain else max(scratch, z.qubits)
    return Cost(ands, ccx, cx, qubits=fresh+rows*width+scratch)


def star(n, k, d, b, *, retain=False):
    """One read-only star log table, including its inverse, excluding walks."""
    return _table(n, k, d, b, True, retain)


GUARD = 5


def _precision(k, d, b):
    if k < 1 or d < 1 or b < 16 or k >= 1 << d:
        raise ValueError("invalid sampler widths")
    L = (k-1).bit_length()+3
    bits = b+GUARD
    terms = bits+1+(3*d+4).bit_length()
    return L, bits, terms, bits+(2*terms).bit_length()


@dataclass(frozen=True)
class Interval:
    log_probability: int
    width: int
    acceptance: Fraction


def proposal(n, k, d, b, x, y):
    """Integer reference on live translated right and (left minus one) endpoints.

    For an inactive deletion no proposal is needed. The public slot number
    here is sum(x-y), just as on any enabled branch of the deletion circuit.
    """
    L, bits, terms, R = _precision(k, d, b)
    if not 0 < len(x) == len(y) <= k or 2*n >= 1 << d:
        raise ValueError("wrong endpoint count or coordinate width")
    coords = [v for pair in zip(y, x) for v in pair]
    if coords[0] < 0 or coords[-1] > 2*n or any(a >= z for a, z in zip(coords, coords[1:])):
        raise ValueError("strict square interlacing required")
    m = sum(x)-sum(y)
    if m > n:
        raise ValueError("strip exceeds the area")
    frac = bits+(2*k-1).bit_length()+3
    e = (4*d+4).bit_length()
    shift = 2*(k-len(x))
    positions = [i+shift*(z >= n) for i, z in enumerate(coords)]
    logs = [(1 << (frac-bits-1)) - _log_entry(m, frac)]*len(x)
    for j, right in enumerate(coords):
        for i, left in enumerate(coords[:j]):
            if not (i % 2 or j % 2):
                continue
            bound = _limit(n, positions[i])+_limit(n, 2*k-1-positions[j])
            gap = right-left
            if gap > bound:
                raise ValueError("strip violates the area promise")
            if gap == 1:
                continue
            odd = _lookup(bound, frac+e, e)[1]
            value = (_odd_log if odd else _log_entry)(gap, frac)
            if i % 2 and j % 2:
                value = -value
            if i % 2:
                logs[i//2] += value
            if j % 2:
                logs[j//2] += value
    return _coin_rows(logs, frac, L, bits, terms, R)


def incremental_proposal(d, b, x, y, logs):
    """Use raw fixed-slot logs and return (original rank, interval) pairs."""
    k = len(x)
    if len(y) != k or len(logs) != k or not all(a >= z for a, z in zip(x, y)):
        raise ValueError("invalid fixed-slot logs")
    live = [i for i in range(k) if x[i] > y[i]]
    if not live:
        return ()
    widths = _precision(k, d, b)
    frac = widths[1]+(2*k-1).bit_length()+3
    bias = (1 << (frac-widths[1]-1)) - _log_entry(sum(x)-sum(y), frac)
    rows = _coin_rows([logs[i]+bias for i in live], frac, *widths)
    return tuple(zip(live, rows, strict=True))


def _coin_rows(logs, frac, L, bits, terms, R):
    rows = []
    for log in logs:
        z = log >> (frac-bits)
        power = max(0, L+((z-(1 << (bits-1))) >> bits))
        delta = ((2+power-L) << bits)-z
        assert 0 <= power < L and 0 <= delta < 1 << terms
        accepted = 1
        for j in range(terms):
            accepted *= _power_word(j-bits-1, R) if (delta >> j) & 1 else (1 << R)
        rows.append(Interval(z, 1 << power, Fraction(accepted, 1 << (terms*R))))
    assert sum(row.width for row in rows) < 1 << L
    return tuple(rows)


def _sampler(k, d, b):
    """Clean amplified rank preparation from the read-only log table."""
    L, bits, terms, R = _precision(k, d, b)
    f, t = k.bit_length(), L.bit_length()
    u = bits+(4*d+4).bit_length()
    h = terms+L+4
    q = terms*R
    # Forward bit operations. A comparison, adder, conditional XOR or
    # decoder split uses at most one CCX and twelve CX per charged bit.
    weight = f+1+h+t+(1 << t)+L
    cdf = 2*(L+1)+1
    read = f+2+u+t+L
    correction = 2*h+terms*(R+2)+16
    tape = k*(weight+cdf+read) + L*(t+2) + correction
    # Three launches (A, A inverse, A), each including reversal of
    # temporary predicates. Charge an exact in-place ripple separately.
    signal = q+f+L+2
    ccx = 3*(2*tape+2*L)+4*(signal+1)
    cx = 3*(24*tape+2*k*(f+2)+12*L+8)
    return Cost(ccx=ccx, cx=cx, ch=6*L,
                qubits=6*tape+2*signal+2*L+16, exposed=signal)


def signed(n, k, d, b, *, retain=False):
    """One square log table and one amplified deletion rank, including cleanup."""
    _precision(k, d, b)
    if k == 1:
        return Cost()  # no choice, including an idle slot
    logs = _table(n, k, d, b+GUARD, False, retain)
    sampler = _sampler(k, d, b)
    return replace(logs.then(sampler), qubits=logs.qubits+sampler.qubits)


def _raw_logs(x, y, frac):
    """Square x masses, including invisible x_i=y_i slots, before rounding."""
    return tuple(
        sum(_log_entry(abs(site-s), frac) for s in y)
        - sum(_log_entry(abs(site-s), frac) for s in x)
        for site in x
    )


def decrement(x, y, logs, index, frac):
    """One finite-difference update on the actual fixed slot arrays."""
    if len(x) != len(y) or len(logs) != len(x) or not 0 <= index < len(x):
        raise ValueError("incompatible update")
    old = x[index]
    if old <= y[index]:
        raise ValueError("empty interval")

    def difference(site):
        q = old-site if old > site else site+1-old
        step = _log_entry(q-1, frac)-_log_entry(q, frac)
        return step if old > site else -step

    result = list(logs)
    for j, site in enumerate(x):
        if j != index:
            change = difference(site)
            result[index] -= change
            result[j] -= change
    for site in y:
        result[index] += difference(site)
    shortened = list(x)
    shortened[index] -= 1
    return tuple(shortened), tuple(result)


@lru_cache(maxsize=256)
def _incremental(n, k, d, b):
    """Initial and per-slot costs, keeping cancelled intervals in fixed slots."""
    e = (4*d+4).bit_length()
    frac = b+GUARD+(2*k-1).bit_length()+3
    w = frac+e
    f = k.bit_length()
    # Initial sums end at zero after the run. No separate inverse needed.
    # Use the *same* public integer log everywhere, including at zero.
    initial_read = _read(2*n, w)
    pairs = k*k+k*(k-1)//2
    adds = (2*k-1)*k
    init = Cost(ands=pairs*(2*d+1+initial_read.ands)+adds*w,
                cx=pairs*(18*d+initial_read.cx)+adds*12*w,
                qubits=initial_read.qubits+4*d+3+w+1)
    # Two scans, of x and y, at full public gap width. Form q, mask it,
    # read a public log difference and add with a coherent sign.
    diff_read = _read(2*n+1, w)
    # q = (old-site) if positive else (site+1-old), with fresh carries.
    # For subtraction of the signed table word invert its sign control.
    scans = Cost(ands=2*k*(4*d+4+diff_read.ands)+3*k*w,
                 cx=2*k*(48*d+16+diff_read.cx+2*w)+3*k*12*w,
                 qubits=diff_read.qubits+20*d+4*w+32)
    # Exact CCX on unchanged-address control tapes, including adjoints.
    # Slot masks, public log(m) subtraction with rounding bias, and
    # one hot rank decode. Gather the endpoint, swap out/back the log.
    setup = k*(2*f+d+w+10)
    route = Cost(ccx=2*setup+2*k*(d+w), cx=24*setup+4*k*w,
                 qubits=6*setup+w+d+16)
    sampler = _sampler(k, d, b)
    step = scans.then(route).then(sampler)
    # Original live flags can be derived from the retained initial strip.
    # Allocate comparator tapes with two copies of slot coordinates and
    # labels. The old boundary budget covers sign, box and list changes.
    flags = k*(f+1)
    init = init.then(Cost(ccx=2*flags, cx=24*flags, qubits=0))
    base = k*w+6*flags+4*k*d
    exposed = k*w+4*k*d
    return (replace(init, qubits=base+init.qubits, exposed=exposed),
            replace(step, qubits=base+route.qubits+scans.then(sampler).qubits,
                    exposed=exposed+sampler.exposed))


def incremental(n, k, d, b, h):
    """One run of h public slots with at most k original intervals."""
    _precision(k, d, b)
    if h < 1 or n < 1 or 2*n >= 1 << d:
        raise ValueError("invalid run or coordinate width")
    if k == 1:
        return Cost()
    start, step = _incremental(n, k, d, b)
    return start.then(step.repeat(h))


def signed_grid(g, c, *, retain=False, update=True):
    """Charge both boundaries of both regions, matching packed_table_cost."""
    n, m = g.n, g.chunks
    k, d, b = c.mode_cap, c.bits, c.angle_bits
    last = 0
    prefix = total = Cost()
    for h, count in pt.run_histogram(g.width):
        while last < h:
            cap = pt._bucket(last+1, k)
            end = min(h, cap) if cap < k else h
            price = signed(n, cap, d, b, retain=retain)
            prefix = prefix.then(price.repeat(end-last))
            last = end
        selected = prefix
        if update:
            rolling = incremental(n, min(h, k), d, b, h)
            selected = min((prefix, rolling), key=lambda price: price.toffoli)
        total = total.then(selected.repeat(4*m*count))
    return total


def benchmark():
    """Reprice only the named components, fixing the published layouts."""
    with (baseline.DATA / "published.csv").open(newline="") as stream:
        layouts = list(csv.DictReader(stream))
    for row in layouts:
        n, m, q, moves, ticks = (int(row[z]) for z in ("n", "chunks", "block", "moves", "ticks"))
        regions = [sw.limits(n, m, q, moves, side) for side in (False, True)]
        assert ticks == sum(x.pulses for x in regions)
        g = replace(sw.compare(n, m), cells=sum(x.cells for x in regions))
        c = sw.precision(g, baseline.EPSILONS["published"])
        old_star, old_signed = int(row["star_tables_ccx"]), int(row["signed_tables_ccx"])
        rest = int(row["grid_ccx_subtotal"])-old_star-old_signed
        for retain in (False, True):
            stars = star(n, c.mode_cap, c.bits, c.angle_bits, retain=retain).repeat(ticks)
            strips = signed_grid(g, c, retain=retain)
            combined = stars.then(strips)
            yield dict(
                n=n, policy="retain" if retain else "stream",
                old_star=old_star, old_signed_tables=old_signed,
                star=stars.toffoli, signed_with_sampler=strips.toffoli,
                components_t=combined.t, components_two_qubit=combined.two_qubit,
                components_qubits=combined.qubits,
                old_table_qubits=int(row["grid_table_qubits_only"]),
                new_grid_partial=rest+combined.toffoli,
                partial_over_rrz=(rest+combined.toffoli)/int(row["rrz_toffoli_class_total"]),
            )


if __name__ == "__main__":
    writer = None
    for result in benchmark():
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=list(result), lineterminator="\n")
            writer.writeheader()
        writer.writerow(result)
        sys.stdout.flush()
