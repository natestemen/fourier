"""Reference maps between absolute boxes, Maya vertices and signed intervals.

Each interval is (a-1, b, row) translated by n on the first two entries.
For a vertical strip all coordinates are in the transposed picture.
See the boundary accounting in docs/qft/compiler/shared-table-cost.md.
"""


def step(vertex, n, row, column):
    """Either add or delete one legal box on a frontier."""
    q = n+column-row
    if not 1 <= q < 2*n:
        raise ValueError("box outside the content range")
    changes = {q, q-2} if q >= 2 else {q}
    return tuple(sorted(set(vertex) ^ changes, reverse=True))


def transpose(vertex, n):
    """Reflect and complement the first 2n occupancy bits."""
    last = 2*n-1
    out = [last-1-i for i in vertex if i != last]
    if len(vertex) % 2 == 0:
        out.append(last)
    return tuple(sorted(out, reverse=True))


def intervals(lower, upper, n, vertical=False):
    """Read the moved bead pairs and recover their absolute row numbers."""
    if vertical:
        lower, upper = transpose(lower, n), transpose(upper, n)
    changes = sorted(set(lower) ^ set(upper), reverse=True)
    if len(changes) % 2:
        # The missing negative sentinel lies just below the stored range.
        changes.append(-1)
    sites = [i for hi, lo in zip(changes[::2], changes[1::2])
             for i in range(lo+1, hi+1)]
    sites.sort()
    if len(sites) % 2:
        raise ValueError("different particle counts")
    starts = list(lower)
    if len(starts) % 2:
        starts.append(-1)
    pieces = list(zip(starts[::2], starts[1::2]))
    rows = []
    for a, b in zip(sites[::2], sites[1::2]):
        row = 1+sum(max(0, hi-max(a, lo)) for hi, lo in pieces)
        rows.append((a, b, row))
    return tuple(rows)


def last_box(entry, n, vertical=False):
    _, b, row = entry
    column = b-n+row
    return (column, row) if vertical else (row, column)
