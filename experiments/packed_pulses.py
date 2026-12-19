"""A public clock for variable-size cells of the staircase grid.

V is the outer loop in both regions. In the first region transpose the
path description. Every real cell spans one or more q-particle pulses.
The bounds depend on capacities alone. The small reference generates
commands from the two immutable lists of seed shapes.
"""
from dataclasses import dataclass
from functools import lru_cache
from math import isqrt

from .packed_frontier import axis


def _positive(*values):
    if any(type(a) is not int or a < 1 for a in values):
        raise ValueError("expected positive integral capacities")


@dataclass(frozen=True)
class Limits:
    cells: int
    pulses: int
    height: int


def _reward(rectangles, w, q):
    """Upper bound for one horizontal shape against one vertical column.

    For each (z,f), pay one for each of the first z nonempty rows
    and one per extra q boxes up to f times in each of those rows.
    All rectangles except possibly the last are nested by inclusion.
    """
    width, height = rectangles[-1]
    first = sum(z for z, _ in rectangles)
    # If q is at least the band count, even the least valuable first
    # box has at least as much value per box as the best extra group.
    # Relax a *fraction* of the last group. With integral rounding
    # omitting a low-value first box can pay for one more full group.
    extra = min((w-width+q-1)//q, w//q) if q >= len(rectangles) else w//q
    if extra == 0:
        return first
    # Sum the top 'extra' multiplicities. For j layers of coverage,
    # take the union of (j prior) and (j-1 prior AND last).
    total = first
    for z, f in reversed(rectangles[:-1]):
        covered = z*f+width*height-z*min(height, f)
        total += min(extra, covered)
        width, height = z, min(height, f)
    return total+min(extra, width*height)


@lru_cache(maxsize=65536)
def limits(n, chunks, q, moves, second):
    """Bound total active cells and clock ticks including rewinds per region."""
    _positive(n, chunks, q, moves)
    if not 2 <= chunks <= n:
        raise ValueError("invalid chunk count")
    w = (n+chunks-1)//chunks
    k = 1+(isqrt(1+8*n)-1)//2
    prefix = []
    cells = rewinds = 0
    best = best_cells = 0
    height = 1
    r = 1
    while r <= w:
        z = min(w, (2*r if second else r)-1)
        cells += chunks*z
        rewinds += max(0, (chunks*z-1)//moves)
        best_cells = max(best_cells, n*cells//r)
        # Between successive heights r+q*f the bound is constant.
        for f in range(1+(min(r, k, w-r+1)-1)//q):
            a = r+f*q
            value = chunks*_reward(prefix+[(z,f)], w, q) + rewinds
            if n*value//a > best:
                best, height = n*value//a, a
        prefix.append((z, (min(r,k)-1)//q))
        r *= 2
    return Limits(best_cells, best, height)


@dataclass(frozen=True)
class Pulse:
    # Edge indices refer to the two global lists in frontier order.
    row: int
    column: int
    hit: int
    offset: int
    first: bool
    last: bool
    step_back: bool
    rewind: tuple

    @property
    def active(self):
        return self.hit >= 0


@dataclass(frozen=True)
class Program:
    rows: tuple
    columns: tuple
    initial: tuple
    lead: tuple
    pulses: tuple
    tail: tuple
    final: tuple


def program(images, domains, w, q, moves, second):
    """Emit the actual active prefix. Blank suffix ticks have no live flags.

    Each move or cell acts on the vertex at the current path position.
    All edge indices are stable. The column IDs follow the row IDs.
    """
    _positive(w, q, moves)
    if len(images) != len(domains) or len(images) < 2:
        raise ValueError("need two axes with equal chunk counts")
    horizontal, vertical = (images, domains) if second else (domains, images)
    rows = tuple(axis(horizontal, w, second, True))
    cols = tuple(axis(vertical, w, not second, False))
    n, h = max(sum(map(sum, images)), sum(map(sum, domains))), len(rows)
    k = 1+(isqrt(1+8*n)-1)//2
    intervals = []
    for j, v in enumerate(cols):
        count = sum(x.band <= v.band if second else x.band < v.band for x in rows)
        a, c = (h-count, h) if second else (0, count)
        intervals.append((a, c))

    def path(side):
        out = []
        prev = h
        for j, pair in enumerate(intervals):
            reach = pair[side]
            out.extend(range(prev-1, reach-1, -1))
            out.append(h+j)
            prev = reach
        out.extend(reversed(range(prev)))
        return tuple(out)

    old, new = path(0), path(1)
    active = [j for j, (a, c) in enumerate(intervals) if c > a]
    if not active:
        return Program(rows, cols, old, old, (), (), new)
    before = h-intervals[active[0]][0]+active[0]
    pulses, hit = [], 0
    for j in active:
        a, c = intervals[j]
        for i in range(a, c):
            cap = min(rows[i].length, cols[j].length, k)
            for offset in range(0, cap, q):
                last = offset+q >= cap
                back = last and i+1 < c
                stop = intervals[j+1][0] if last and i+1 == c and j < active[-1] else c
                rewind = tuple(range(c-1, stop-1, -1))
                pulses.append(Pulse(i, h+j, hit, offset, offset == 0, last, back,
                                    rewind[:moves]))
                for start in range(moves, len(rewind), moves):
                    pulses.append(Pulse(-1, -1, -1, 0, False, False, False,
                                        rewind[start:start+moves]))
            hit += 1
    after = h-intervals[active[-1]][1]+active[-1]+1
    return Program(rows, cols, old, old[:before], tuple(pulses), new[after:], new)


@dataclass(frozen=True)
class Column:
    """One V run. Intervals [a,c) and [start,end) are half open."""
    a: int
    c: int
    start: int
    end: int
    useful: int
    gap: int
    hit: int
    blocks: int


@dataclass(frozen=True)
class Directory:
    """Read-only metadata. There is no record per cell, pulse or move."""
    row_blocks: tuple[int, ...]
    columns: tuple[Column, ...]
    q: int
    moves: int
    ticks: int
    cells: int


def directory(images, domains, w, q, moves, second):
    """Compile each column by scanning H. Keep only the two linear lists.

    The number of blocks in a cell is the minimum of the two run values,
    so the division by q is done just once per run. The saved seed shapes
    determine all the metadata, including occupied but zero-duration columns.
    """
    _positive(w, q, moves)
    if len(images) != len(domains) or len(images) < 2:
        raise ValueError("need two axes with equal chunk counts")
    horizontal, vertical = (images, domains) if second else (domains, images)
    rows = tuple(axis(horizontal, w, second, True))
    n = max(sum(map(sum, images)), sum(map(sum, domains)))
    k = 1+(isqrt(1+8*n)-1)//2

    def blocks(run):
        return (min(run.length, k)+q-1)//q

    row_blocks = tuple(map(blocks, rows))
    spans = []
    for col in axis(vertical, w, not second, False):
        v = blocks(col)
        count = useful = 0
        for row, u in zip(rows, row_blocks):
            if row.band < col.band+int(second):
                count += 1
                useful += min(u, v)
        a = len(rows)-count if second else 0
        spans.append((a, a+count, useful, v))

    # Nonempty columns form a prefix. From the last active column use
    # the separate endpoint walk, even if there are trailing idle columns.
    clock = hit = 0
    columns = []
    for j, (a, c, useful, v) in enumerate(spans):
        gap = 0
        if j+1 < len(spans) and spans[j+1][2]:
            gap = c-spans[j+1][0]
        # Up to 'moves' forward edges fit on the last useful tick itself.
        end = clock+useful+max(0, gap-1)//moves
        columns.append(Column(a, c, clock, end, useful, gap, hit, v))
        clock = end
        hit += c-a
    return Directory(row_blocks, tuple(columns), q, moves, clock, hit)


def decode(table, tick):
    """Read one public tick in any order by a V scan followed by an H scan.

    Beyond the final tick the result is a blank command. A rewind-only
    command has no cell but may have a nonempty sequence of forward moves.
    """
    if type(tick) is not int or tick < 0:
        raise ValueError("tick must be a nonnegative integer")
    selected = Column(0, 0, 0, 0, 0, 0, 0, 0)
    column = -1
    for j, item in enumerate(table.columns):
        if item.start <= tick < item.end:
            selected = item
            column = len(table.row_blocks)+j

    elapsed = tick-selected.start if column >= 0 else 0
    # Rewind commands begin on the final useful tick, not the next tick.
    rewind = ()
    if elapsed+1 >= selected.useful and selected.gap:
        lo = (elapsed+1-selected.useful)*table.moves
        hi = min(lo+table.moves, selected.gap)
        rewind = tuple(range(selected.c-1-lo, selected.c-1-hi, -1))

    result = Pulse(-1, -1, -1, 0, False, False, False, rewind)
    cursor = 0
    for i, u in enumerate(table.row_blocks):
        live = selected.a <= i < selected.c
        end = cursor+(min(u, selected.blocks) if live else 0)
        if cursor <= elapsed < end:
            last = elapsed+1 == end
            result = Pulse(i, column, selected.hit+i-selected.a, (elapsed-cursor)*table.q,
                           elapsed == cursor, last, last and i+1 < selected.c, rewind)
        cursor = end
    return result
