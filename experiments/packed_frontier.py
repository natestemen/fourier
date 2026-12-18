"""Classical reference for shape-controlled Young sweeps and offline wiring.

The schedule reads only saved chunk shapes.  Routing permutes opaque tokens,
never their copies.  This checks the layout, not the Young amplitudes or a
Clifford+T compilation.  Python sorting stands for a reversible sorted join.
"""

from dataclasses import dataclass
from itertools import accumulate


def bands(shape, w):
    """Complete-row dyadic bands, including the public empty bands."""
    if w < 1 or sum(shape) > w or any(x <= 0 for x in shape):
        raise ValueError("invalid chunk")
    if any(x < y for x, y in zip(shape, shape[1:])):
        raise ValueError("rows must be nonincreasing")
    return tuple(tuple(shape[(1 << j)-1:(2 << j)-1]) for j in range(w.bit_length()))


def ranked_bands(shape, w):
    """Each triple gives the original index, mass and public transfer cap."""
    rows = bands(shape, w)
    order = sorted(range(len(rows)), key=lambda j: (-sum(rows[j]), j))
    return tuple((j, sum(rows[j]), w//r) for r, j in enumerate(order, 1))


@dataclass(frozen=True)
class Run:
    chunk: int
    band: int
    index: int
    length: int


def axis(shapes, w, descending, horizontal):
    """Stable order across chunks. In V order enumerate actual columns."""
    chunks = [bands(shape, w) for shape in shapes]
    indices = range(w.bit_length())
    for j in reversed(indices) if descending else indices:
        for chunk, rows in enumerate(chunks):
            lengths = rows[j]
            if not horizontal and lengths:
                height = len(lengths)
                for c in range(lengths[0]):
                    while lengths[height-1] <= c:
                        height -= 1
                    yield Run(chunk, j, c, height)
            else:
                for r, length in enumerate(lengths):
                    yield Run(chunk, j, r, length)


@dataclass(frozen=True)
class Step:
    # A pair means a cell. One ID means moving the stored vertex by one edge.
    ids: tuple[int, ...]
    direction: int = 0


@dataclass(frozen=True)
class Phase:
    rows: tuple[Run, ...]
    columns: tuple[Run, ...]
    initial: tuple[int, ...]
    steps: tuple[Step, ...]
    final: tuple[int, ...]

    def spans(self, cap):
        """Each event addresses at most two intervals, independent of hits."""
        if cap <= 0:
            raise ValueError("nonpositive interval cap")
        sizes = [min(cap, run.length) for run in self.rows + self.columns]
        starts = tuple(accumulate(sizes, initial=0))
        return tuple(tuple((starts[i], starts[i+1]) for i in step.ids)
                     for step in self.steps)


def phase(images, domains, w, second=False):
    """Construct one of the two ragged sweeps, with a fresh run layout.

    Row IDs start at zero and column IDs follow them.  The path is traversed
    from southwest to northeast.  At a cut where c rows have been processed
    in a column, that column edge follows the bottom r-c row edges.
    """
    rows = tuple(axis(images, w, descending=True, horizontal=second))
    cols = tuple(axis(domains, w, descending=False, horizontal=not second))
    r = len(rows)
    cut = r
    reaches = []
    for col in cols:
        while cut and rows[cut-1].band <= col.band:
            cut -= 1
        reaches.append(cut)
    path = []
    row = r
    for j, processed in enumerate(reaches):
        stop = processed if second else 0
        path.extend(range(row-1, stop-1, -1))
        row = stop
        path.append(r+j)
    path.extend(range(row-1, -1, -1))
    initial = tuple(path)
    steps = []
    pos = 0

    def walk(end):
        nonlocal pos
        while pos < end:
            steps.append(Step((path[pos],), 1))
            pos += 1
        while pos > end:
            pos -= 1
            steps.append(Step((path[pos],), -1))

    for j, split in enumerate(reaches):
        for i in range(split, r) if second else range(split):
            walk(r-i+j)
            if (path[pos-1], path[pos]) != (i, r+j):
                raise ArithmeticError("not an exposed valley")
            steps.append(Step((i, r+j)))
            path[pos-1], path[pos] = path[pos], path[pos-1]
    walk(len(path))
    return Phase(rows, cols, initial, tuple(steps), tuple(path))


def rotate_events(bank, events, width, slots):
    """Exercise the offline wiring with a noncommuting permutation per event.

    An event is an ordered tuple of half-open spans, with at most width
    distinct tokens in total.  Rotate its addressed tokens one step to the
    left.  The returned trace records public bank sizes, including padding.
    Only the wiring permutation is reversed on the way out of a recursive
    call, so the next call sees the changed payload even on shared IDs.
    """
    if not bank or width < 1 or not 0 <= len(events) <= slots:
        raise ValueError("invalid public capacities")
    tile = 1 << (max(1, len(bank)//width).bit_length()-1)
    trace = []
    payload = list(bank)

    def visit(labels, first, count):
        trace.append((len(labels), count))
        # Labels and the selection order are immutable classical data.  A
        # child sees only the front part of the rearranged parent bank.
        selected = {}
        for event in events[first:first+count]:
            touched = 0
            for a, b in event:
                if not 0 <= a <= b <= len(bank):
                    raise ValueError("span outside the bank")
                for key in range(a, b):
                    selected.setdefault(key, len(selected))
                touched += b-a
            if touched > width or (count == 1 and len(selected) != touched):
                raise ValueError("invalid event width or aliasing")
        order = sorted(range(len(labels)), key=lambda i: selected.get(labels[i], len(selected)))
        routed = [labels[i] for i in order]
        if routed[:len(selected)] != list(selected):
            raise ArithmeticError("requested token absent from the parent")
        # Turn the gather into swaps using metadata alone.
        pos = {key: i for i, key in enumerate(labels)}
        swaps = []
        for i, key in enumerate(routed):
            j = pos[key]
            if i != j:
                swaps.append((i, j))
                pos[labels[i]], pos[key] = j, i
                labels[i], labels[j] = labels[j], labels[i]
                payload[i], payload[j] = payload[j], payload[i]
        if count == 1:
            for i in range(len(selected)-1):
                payload[i], payload[i+1] = payload[i+1], payload[i]
        else:
            capacity = min(len(labels), count*width)
            for offset in (0, count//2):
                visit(labels[:capacity], first+offset, count//2)
        for i, j in reversed(swaps):
            payload[i], payload[j] = payload[j], payload[i]

    for first in range(0, slots, tile):
        visit(list(range(len(bank))), first, tile)
    return payload, tuple(trace)
