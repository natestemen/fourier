"""Packed clock commands computed on unchanged V and H directories."""
from functools import cached_property

from attrs import frozen
from qualtran.resource_counting import QubitCount

from .. import normalized_masses as nm
from .boolean import BooleanBloq, Profile, Tape, chunks
from .frontier import Ops


def flatten(rows):
    return tuple(bit for row in rows for bit in row)


def index_ones(n):
    """Popcount of 0 through n-1, summed by bit position."""
    total = 0
    for j in range(n.bit_length()):
        half = 1 << j
        cycles, tail = divmod(n, 2*half)
        total += cycles*half+max(0, tail-half)
    return total


def fields(word, *widths):
    assert sum(widths) == len(word)
    start = 0
    for width in widths:
        yield word[start:start+width]
        start += width


def select(c, bit, src, dst):
    for x, y in zip(src, dst, strict=True):
        c.ccx(bit, x, y)


def times(c, word, factor):
    """Constant multiplication modulo the current width."""
    terms = [c.allocate(i)+word[:len(word)-i] for i in range(len(word)) if factor >> i & 1]
    result = terms[0]
    for term in terms[1:]:
        result = nm._add(c, result, term)[0]
    return result


@frozen
class Decode(BooleanBloq):
    """Tick to two window requests, hit, particle offset, flags and rewinds.

    Each H record holds block count, address and length. V records hold
    the eight Column fields in packed_pulses followed by address and length.
    Output field order is specified by command_widths. All addresses are
    zero based. A zero length means the corresponding window stays closed.
    """

    s: int
    rows: int
    columns: int
    q: int
    moves: int

    def __attrs_post_init__(self):
        if (min(self.rows, self.columns, self.moves, self.q) < 1
                or max(self.rows, self.columns, self.moves, self.q) >= 1 << self.s):
            raise ValueError("directory dimensions do not fit")

    @property
    def command_widths(self):
        s = self.s
        return (s, s, s, s, 2*s, s, 1, 1, 1, 1)+(s, s)*self.moves

    @property
    def widths(self):
        return dict(tick=2*self.s, horizontal=3*self.s*self.rows, vertical=13*self.s*self.columns,
                    command=sum(self.command_widths))

    def write(self, c, tick, horizontal, vertical, command):
        t, s = Ops(c), self.s
        v = c.allocate(13*s)
        for item in chunks(vertical, 13*s):
            lo, hi = item[2*s:4*s], item[4*s:6*s]
            before = t.greater(lo, tick)
            c.x(before)
            select(c, t.and2(before, t.greater(hi, tick)), item, v)
        a, end, start, _, useful, gap, base, blocks, vaddr, vlen = fields(
            v, s, s, 2*s, 2*s, s, s, 2*s, s, s, s)
        elapsed = nm._sub(c, tick, start)[0]
        now = elapsed[:s]
        after = t.advance(now, nm._one(c))
        delta, can_rewind = nm._sub(c, after, useful)
        first = times(c, delta, self.moves)
        requests = []
        for j in range(self.moves):
            rank = nm._add(c, first, t.constant(j, s))[0]
            enabled = t.and2(can_rewind, t.greater(gap, rank))
            index = nm._sub(c, end, t.advance(rank, nm._one(c)))[0]
            requests.append((enabled, index, c.allocate(2*s)))
        cursor = c.allocate(s)
        chosen = c.allocate(4*s)
        live, begin, last, back = c.allocate(4)
        for i, item in enumerate(chunks(horizontal, 3*s)):
            pos = t.constant(i, s)
            count, address = item[:s], item[s:]
            valid = t.greater(a, pos)
            c.x(valid)
            valid = t.and2(valid, t.greater(end, pos))
            shorter = nm._mux(c, t.greater(count, blocks), blocks, count)
            stop = nm._add(c, cursor, t.mask(valid, shorter))[0]
            left = t.greater(cursor, now)
            c.x(left)
            inside = t.and2(left, t.greater(stop, now))
            select(c, inside, address+cursor+pos, chosen)
            c.cx(inside, live)
            c.ccx(inside, t.equal(cursor, now), begin)
            finishing = t.and2(inside, t.equal(stop, after))
            c.cx(finishing, last)
            c.ccx(finishing, t.greater(end, t.advance(pos, nm._one(c))), back)
            for enable, index, target in requests:
                select(c, t.and2(enable, t.equal(pos, index)), address, target)
            cursor = stop
        haddr, hlen, origin, row = fields(chosen, s, s, s, s)
        hit = nm._add(c, base, nm._sub(c, row, a)[0]+c.allocate(s))[0]
        offset = times(c, nm._sub(c, now, origin)[0], self.q)
        result = (haddr+hlen+t.mask(live, vaddr+vlen+hit+offset)+(live, begin, last, back)
                  +flatten(target for _, _, target in requests))
        for x, y in zip(result, command, strict=True):
            c.copy(x, y)

    @cached_property
    def profile(self):
        # All iterations have the same wire shape. Only loading the public
        # H position changes the number of X gates. Count its popcount once.
        def small(h, v):
            return Decode(self.s, h, v, self.q, self.moves).program(False).profile

        base = small(1, 1)
        h, v = small(2, 1), small(1, 2)
        slope_h = Profile(**{k: getattr(h, k)-getattr(base, k)-int(k == "x") for k in vars(h)})
        slope_v = Profile(**{k: getattr(v, k)-getattr(base, k) for k in vars(v)})
        return (base+(self.rows-1)*slope_h+(self.columns-1)*slope_v
                + Profile(x=index_ones(self.rows)))


# The size of every record is fixed. When counting, trace a single
# representative of each loop and scale only its private operations.
def loop(c, count):
    if c.ops is not None or count < 2:
        yield from range(count)
    else:
        before = c.profile
        yield 0
        after = c.profile
        c.n += (count-1)*(after.work-before.work)
        for key in ("x", "cx", "products", "copies", "swaps"):
            c.tally[key] += (count-1)*(getattr(after, key)-getattr(before, key))


@frozen
class Span(BooleanBloq):
    """Compute one column interval, then return the row-scan scratch."""
    s: int
    capacity: int
    second: bool

    @property
    def widths(self):
        s = self.s
        return dict(rows=self.capacity*(2*s+1), total=s, column=2*s+1, interval=4*s)

    @cached_property
    def profile(self):
        c = Tape()
        self.write(c, tuple(range(2*self.s+1)), tuple(range(self.s)),
                   tuple(range(2*self.s+1)), tuple(range(4*self.s)))
        return c.profile

    def write(self, c, rows, total, column, interval):
        s, t = self.s, Ops(c)
        key, blocks, active = fields(column, s, s, 1)
        count, useful = c.allocate(s), c.allocate(s)
        for i in loop(c, self.capacity):
            start = (2*s+1)*i
            band, u, live = fields(rows[start:start+2*s+1], s, s, 1)
            if self.second:
                lt = t.greater(band, key)
                c.x(lt)
            else:
                lt = t.greater(key, band)
            chosen = t.and2(lt, t.and2(live[0], active[0]))
            count = t.advance(count, chosen)
            duration = nm._mux(c, t.greater(u, blocks), blocks, u)
            useful = nm._add(c, useful, t.mask(chosen, duration))[0]
        a = nm._sub(c, total, count)[0] if self.second else c.allocate(s)
        stop = nm._add(c, a, count)[0]
        for x, y in zip(a+stop+count+useful, interval, strict=True):
            c.copy(x, y)


def rewind_ticks(c, gap, divisor):
    """max(gap-1,0) // divisor by restoring division, including divisor one."""
    t = Ops(c)
    numerator = t.advance(gap, t.nonzero(gap), backward=True)
    width = divisor.bit_length()+1
    if divisor.bit_count() == 1:
        shift = width-2
        return numerator[shift:]+c.allocate(shift)
    denominator = t.constant(divisor, width)
    remainder = c.allocate(width)
    digits = []
    for bit in reversed(numerator):
        trial = (bit,)+remainder[:-1]
        diff, ge = nm._sub(c, trial, denominator)
        remainder = nm._mux(c, ge, diff, trial)
        digits.append(ge)
    return tuple(reversed(digits))


@frozen
class Directory(BooleanBloq):
    """Compile both clock tables from two occupied lists of seed runs.

    Each run is (band, address, length). Runs are sorted by band in the
    traversal order. Length zero denotes padding at the end of the list.
    """

    s: int
    capacity: int
    k: int
    q: int
    moves: int
    second: bool

    def __attrs_post_init__(self):
        if (min(self.k, self.moves, self.q, self.capacity) < 1
                or max(self.k, self.moves, self.q, self.capacity) >= 1 << self.s):
            raise ValueError("directory dimensions do not fit")

    @cached_property
    def profile(self):
        # The counting pass visits only the first input and output record.
        c = Tape()
        self.write(c, *(tuple(range(w//self.capacity)) for w in self.widths.values()))
        return c.profile

    @property
    def widths(self):
        s, n = self.s, self.capacity
        return dict(h=3*s*n, v=3*s*n, horizontal=3*s*n, vertical=13*s*n)

    @cached_property
    def scan(self):
        return Span(self.s, self.capacity, self.second)

    def build_call_graph(self, ssa):
        return {**self.profile.graph(), self.scan: 2*self.capacity}

    def my_static_costs(self, cost_key):
        if isinstance(cost_key, QubitCount):
            temp = self.scan.profile
            return super().my_static_costs(cost_key)+temp.work+temp.products
        return NotImplemented

    def write(self, c, h, v, horizontal, vertical):
        s, n = self.s, self.capacity
        t = Ops(c)

        def records(data):
            result = []
            for i in loop(c, n):
                key, start, length = fields(data[i*3*s:(i+1)*3*s], s, s, s)
                blocks = c.allocate(s)
                for j in range(0, self.k, self.q):
                    blocks = t.advance(blocks, t.greater(length, t.constant(j, s)))
                result.append((key, start, length, blocks, t.nonzero(length)))
            return result

        rows, columns = records(h), records(v)
        total = c.allocate(s)
        for i in loop(c, n):
            _, addr, length, count, valid = rows[i]
            total = t.advance(total, valid)
            for x, y in zip(count+addr+length, horizontal[3*s*i:3*s*(i+1)], strict=True):
                c.copy(x, y)

        inputs = flatten(key+u+(live,) for key, _, _, u, live in rows)
        spans = []
        for j in loop(c, n):
            key, addr, length, blocks, active = columns[j]
            interval = c.allocate(4*s)
            c.invoke(self.scan, inputs, total, key+blocks+(active,), interval)
            spans.append((*fields(interval, s, s, s, s), blocks, addr, length))
        clock, hit = c.allocate(2*s), c.allocate(2*s)
        # Sentinel column supplies an empty successor for the last gap.
        if c.ops is not None:
            empty = c.allocate(s)
            spans.append((empty,)*7)
        else:
            # The sentinel is a single constant bank, outside the loop.
            c.allocate(s)
            spans.append(spans[0])
        zero = c.allocate(s)
        for j in loop(c, n):
            a, stop, count, useful, blocks, addr, length = spans[j]
            next_a, _, _, next_useful, *_ = spans[j+1]
            gap = t.mask(t.nonzero(next_useful), nm._sub(c, stop, next_a)[0])
            extra = rewind_ticks(c, gap, self.moves)
            duration = nm._add(c, useful, extra)[0]
            finish = nm._add(c, clock, duration+zero)[0]
            record = a+stop+clock+finish+useful+gap+hit+blocks+addr+length
            for x, y in zip(record, vertical[13*s*j:13*s*(j+1)], strict=True):
                c.copy(x, y)
            clock = finish
            hit = nm._add(c, hit, count+zero)[0]
