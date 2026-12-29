"""Boundary budgets for a grid storing each vertex as 2K sparse toggles.

See docs/qft/compiler/{extraction-cost,shared-table-cost,table-tradeoff}.md
for the register contracts. Count a fresh AND and its measured inverse
together as one, a Fredkin as one and XOR/copy as zero. On a retained
Boolean tape a word addition, comparison, mask or mux thus fits s ANDs.
Always unwind the tape from restored sources. Mutable payloads pay every
switch in both directions, including switches around a Young action.

These are construction estimates. They exclude the sampler and log tables,
Young generators, positions, placement digits, uniform launches and the
Fourier children. There is no peak workspace allocation for retained tapes.
"""
from functools import lru_cache
from math import gcd

from attrs import frozen

from .. import normalized_masses as nm
from ..shared_lookup_cost import _merge, _merge_size
from ..shared_table_cost import run_histogram
from .boolean import BooleanBloq, chunks
from .decoder import select
from .frontier import Ops
from .walk import copy


@frozen
class AxisGather(BooleanBloq):
    """Open a contiguous interval. Leave the remote complement rotated.

    Only the opposite axis is queried during use of the local payload.
    Apply the adjoint after use to restore the complement and write back.
    The public choice matches the two gather ceilings in support_cost.
    """
    n: int
    v: int
    inverse: bool = False

    def __attrs_post_init__(self):
        if not 1 <= self.v <= self.n:
            raise ValueError("invalid gather capacity")

    @property
    def widths(self):
        s = self.n.bit_length()+2
        return dict(offset=s, length=s, bank=3*s*self.n, local=3*s*self.v)

    def adjoint(self):
        return AxisGather(self.n, self.v, not self.inverse)

    def write(self, c, offset, length, bank, local):
        n, v, s = self.n, self.v, len(offset)
        t, width = Ops(c), (n-1).bit_length()
        data, dest = chunks(bank, 3*s), chunks(local, 3*s)
        rotate = 6*(width*n+v) <= 8*n*v

        def swap(flag, left, right):
            for x, y in zip(left, right, strict=True):
                c.swap(flag, x, y)

        if rotate:
            for bit in range(width):
                step = 1 << bit
                for root in range(gcd(n, step)):
                    i = root
                    while (i+step) % n != root:
                        j = (i+step) % n
                        swap(offset[bit], data[i], data[j])
                        i = j
        for i, target in enumerate(dest):
            live = t.greater(length, t.constant(i, s))
            if rotate:
                swap(live, data[i], target)
            else:
                key = nm._add(c, offset, t.constant(i, s))[0]
                for j, source in enumerate(data):
                    hit = t.and2(live, t.equal(key, t.constant(j, s)))
                    swap(hit, source, target)
        if self.inverse:
            c.middle.reverse()


def support_cost(n, w, v):
    """One extraction including seed transfers, chunk width w, capacity v."""
    if not 1 <= v <= n or not 1 <= w <= n:
        raise ValueError("invalid extraction capacities")
    s = n.bit_length()+2
    # Open a contiguous axis interval, act and close. Cyclically shift
    # by the offset using at most n swaps per offset bit, then swap the
    # live prefix into local registers. Leave the remainder rotated while
    # acting. Alternatively scan live equalities and swap three fields.
    gather = min(6*((n-1).bit_length()*n+v), 8*n*v)
    # On the opposite axis write the new partner into a fresh array,
    # swap and erase by the inverse. For each pair use one live equality
    # and one mask on (p+i) XOR (p+g(i)). The source stays fixed per pass.
    opposite = 4*n*v
    # Per ordered pair on the local axis, while g and partners are fixed:
    # deposit gU flags (1), gather gU ranks (2), scatter action ranks (2).
    # Keep this work through the action. Gather/scatter two box words
    # with live equality (3+3), then relabel partners in fresh storage
    # and clear the old array (2+2). See extraction_cost.supported_action.
    local = (1+2+2+6+4)*v*v
    # Four rank conversions including inverses. For each earlier pair
    # compare y < x, decrement x on this flag, erase via x >= y. Distinct
    # keys include fixed points in the tail. Erase decrement borrows
    # high-to-low before changing their lower controls (qft_placement).
    ranks = 4*(3*v*(v-1)//2+2*v)
    # Offsets x,z and live (3), active and rank prefixes plus identity
    # tail (6), loading/clearing factorial digits and masks (6), two
    # translations, masking and transferring exposed indices (8), flags
    # (9, including regenerated gather offsets and masks on scatter).
    # For each of two seed reads pay equality and two payload words
    # per candidate. Two offset selections from w bands each allow the
    # rank equality, four field copies and three masks.
    controls = 32*v+6*w*v+16*w
    return s*(gather+opposite+local+ranks+controls)


def transfer_cost(g):
    """All calls of the ranked-cap layout. Keep immutable shape tapes."""
    n, m, w = g.n, g.chunks, g.width
    s = n.bit_length()+2
    # Reciprocal matching (one equality) and output columns and final
    # shape (three equality + increment scans). Label payloads are public.
    interface = 7*s*n*n
    # Per ordered pair: interval tests, row prefixes, row/column/band
    # fields (8), rank in (band,column,row) order (4), scatter at most
    # four fields by rank (5), band lengths, nontriviality and ranking
    # by size then index (9), selected offsets and records (10).
    seeds = 2*m*36*s*w*w
    # Per axis: stable ranks of positions and bands (at most three key
    # words and one count), inverse lookup, masked prefix lengths and
    # scatter of offsets. Retain both permutations through final unsort.
    bands = m*w.bit_length()
    grouping = 2*20*s*(n*n+bands*bands)
    return (interface+seeds+grouping + 4*support_cost(n, w, n)
            + 8*m*support_cost(n, w, w)
            + 4*m*sum(support_cost(n, w, v) for v in g.band_caps))


def interval_cost(k, cap, s):
    """One interval tape including merge, transpose and row recovery."""
    half = 1 << (2*k-1).bit_length()
    # Per input toggle pay encode, reflect, optional high sentinel and
    # padding. Compare only keys, switch key and one source bit together.
    merge = 4*k*4*s + (2*s+1)*_merge_size(half, half)
    # Per merged key: sentinel tests, segment length, two running totals
    # with masks, two offsets and flags. Per pair of ranks: two threshold
    # comparisons and three conditional word copies per record, then
    # ranks, two sites, row, endpoint corrections and blank-tail masks.
    return merge + 2*half*12*s + cap*s*(10*half+12)


@lru_cache(maxsize=8192)
def run_cost(k, h, s):
    """One public run with h box slots, at one boundary on one axis."""
    cap = min(k, h)
    # Copy out vertices from the path of ordinary old words, or XOR
    # them away at expansion. Keep the entire intermediate path through
    # copy-out. A box toggles sites q and q-2 with q=n+column-row.
    # At each of 2K entries compare against the site (>, ==), test
    # enabled insert/delete and position (at most six scalar ANDs), then
    # mux between unchanged, shifted left/right, or the new key (3s).
    # A legal vertex has fewer than 2K toggles, so one intermediate
    # insertion fits. Per slot allow 8s for q, masks and blank handling.
    path = h*(2*2*k*8+8)*s
    # Decode the immutable endpoint pair once. Shorten a private copy
    # of x in fixed slots with y and row unchanged. At exhaustion x=y.
    # On the rebuild path pack live x,y by stream_frontier._Tape.pack
    # before sampling and undo from unchanged x,y. Charge even for
    # incremental runs. Each switch needs three control ANDs, one flag,
    # remaining rank bits and the two words. Count the prefix scan too.
    depth = (cap-1).bit_length()
    size = 1 << depth
    pack = size*(depth+1) + size*depth//2*(2*s+depth+4)
    # Per slot allow 20s per original interval: live comparison, masks
    # for two packed fields and rank prefix (4), comparison with sample,
    # flags and copying x,row (5), recover sampled rank by row equality
    # and a masked rank XOR before shortening (3), select by emitted row
    # and decrement x (3), length sum, parity and enables (5). For V
    # the inversion parity is the inclusive prefix XOR of (x-y) parity
    # through the selected slot, flipped once to exclude the chosen box.
    # 12s covers slot enable, column x-n+row, output masks and padding.
    steps = h*(pack+s*(20*cap+12))
    return path + interval_cost(k, cap, s) + steps


def strip_cost(g, c):
    """Both boundaries of both regions. Includes the former toggle_ct."""
    s = g.n.bit_length()+2
    return 4*g.chunks*sum(count*run_cost(c.mode_cap, h, s)
                          for h, count in run_histogram(g.width))


@frozen
class StripIntervals(BooleanBloq):
    """XOR increasing (left, right, row) triples, padded with zero triples.

    A merged event of key t=site+1 starts a segment at t-1 and runs down
    to the next key inclusive. At ties the segment length is zero. At an
    exclusive segment let P and Q count the earlier symmetric difference
    sites and lower beads. The site at descending rank r is t-1+P-r.
    For each left endpoint the lower bead is present, so its one-based
    row is 1+Q-P+r. Read both from the same segment, avoiding a second
    pass over all lower-shape intervals.
    """
    n: int
    k: int
    cap: int
    vertical: bool

    def __attrs_post_init__(self):
        if not 1 <= self.cap <= self.k or not 1 <= self.cap <= self.n:
            raise ValueError("invalid interval capacity")

    @property
    def widths(self):
        s = self.n.bit_length()+2
        return dict(lower=2*self.k*s, upper=2*self.k*s, out=3*self.cap*s)

    def _keys(self, c, t, data, s):
        # In vertical coordinates use 2n-t, dropping a zero reflection.
        # Insert high key 2n at the first blank iff the old live count
        # was even. Remaining blanks become sentinel 2n+1 at the head.
        records = chunks(data, s)
        for i, record in enumerate(records):
            if self.vertical:
                index = len(records)-i-1
                word = records[index]
                reflected = nm._sub(c, t.constant(2*self.n-1, s), word[:-1]+(t.bit(),))[0]
                blank = t.constant(2*self.n+1, s)
                if index % 2 == 0:
                    if index:
                        c.cx(records[index-1][-1], blank[0])
                    else:
                        c.x(blank[0])
                yield nm._mux(c, word[-1], reflected, blank)
            else:
                yield t.advance(record[:-1]+(t.bit(),), record[-1])

    def write(self, c, lower, upper, out):
        t, s = Ops(c), self.n.bit_length()+2
        half = 1 << (2*self.k-1).bit_length()
        records = []
        for tag, bits in ((1, lower), (0, upper)):
            keys = list(self._keys(c, t, bits, s))
            keys.extend(t.new(s) for _ in range(half-2*self.k))
            records.extend(key+t.constant(tag, 1) for key in keys)
        for i, j in _merge(tuple(range(half)), tuple(range(half, 2*half))):
            swap = t.greater(records[j][:-1], records[i][:-1])
            t.swap(swap, records[i], records[j])

        diff, low = t.new(2)
        p, q = t.new(s), t.new(s)
        segments = []
        for record, nxt in zip(records, records[1:]+[t.new(s+1)], strict=True):
            key, source = record[:-1], record[-1]
            live = t.greater(t.constant(2*self.n+1, s), key)
            c.cx(live, diff)
            c.cx(t.and2(live, source), low)
            span = nm._sub(c, key, nxt[:-1])[0]
            base = t.advance(nm._add(c, key, p)[0], nm._one(c), backward=True)
            row = t.advance(nm._sub(c, q, p)[0], nm._one(c))
            p = nm._add(c, p, t.mask(diff, span))[0]
            q = nm._add(c, q, t.mask(low, span))[0]
            segments.append((p, base, row))

        words = chunks(out, s)
        for i in range(2*self.cap):
            # A negative rank wraps above the final prefix sum. Its
            # threshold never fires, so the output stays blank.
            rank = nm._sub(c, p, t.constant(i+1, s))[0]
            loc, bead, prev = t.new(s), t.new(s), t.bit()
            for end, base, row in segments:
                flag = t.greater(end, rank)
                c.cx(flag, prev)
                select(c, prev, base, loc)
                if i % 2 == 0:
                    select(c, prev, row, bead)
                prev = flag
            offset = 3*(i//2)
            copy(c, t.mask(prev, nm._sub(c, loc, rank)[0]), words[offset+i%2])
            if i % 2 == 0:
                copy(c, t.mask(prev, nm._add(c, bead, rank)[0]), words[offset+2])
