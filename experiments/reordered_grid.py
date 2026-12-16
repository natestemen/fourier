"""Reorder image and domain runs, then undo the order on signed chains.

The computational basis change is literal permutation composition,
preserving the order within each run. On output we use exterior exchange
matrices on adjacent intermediate shapes. We do not assume that the
permutation fixing the signed orbit representative has positive phase.
This is a small dense reference, not a gate implementation.
"""
from functools import lru_cache
from itertools import permutations

import numpy as np

if __package__:
    from .double_pieri import path_basis, signed_transform
    from .strip_exchange import exchange
else:
    from double_pieri import path_basis, signed_transform
    from strip_exchange import exchange


def stable_schedule(runs, first):
    """Return grouped runs, the new index of each original slot, and swaps."""
    if first not in (-1, 1):
        raise ValueError("unknown first sign")
    work = []
    offset = 0
    schedule = []
    for size, sign in runs:
        if size <= 0 or sign not in (-1, 1):
            raise ValueError("expected positive run lengths and signs")
        work.append(((size, sign), tuple(range(offset, offset+size))))
        offset += size
        j = len(work)-1
        while j and work[j][0][1] == first and work[j-1][0][1] != first:
            work[j-1], work[j] = work[j], work[j-1]
            schedule.append(j-1)
            j -= 1
    new_index = [None]*offset
    for j, old in enumerate(i for _, slots in work for i in slots):
        new_index[old] = j
    return tuple(item for item, _ in work), tuple(new_index), tuple(schedule)


def permutation_rows(left_map, right_map):
    """For each input p, give the row of g_left p g_right^{-1}."""
    if len(left_map) != len(right_map):
        raise ValueError("different group sizes")
    n = len(left_map)
    group = tuple(permutations(range(n)))
    where = {w: i for i, w in enumerate(group)}
    inverse = np.argsort(right_map)
    return [where[tuple(left_map[p[i]] for i in inverse)] for p in group]


def _exchange_step(runs, j, chain):
    """One column of the chain change, in the physical skew-vector gauge."""
    if runs[j][1] == runs[j+1][1]:
        raise ValueError("exchange requires opposite signs")
    first_vertical = runs[j][1] == -1
    h = runs[j if first_vertical else j+1][0]
    base = chain[j-1] if j else ()
    block = exchange(base, chain[j+1], h)
    if first_vertical:
        col = block.vertical.index(chain[j])
        outputs = zip(block.horizontal, block.matrix[:, col])
    else:
        row = block.horizontal.index(chain[j])
        outputs = zip(block.vertical, block.matrix[row, :])
    for mid, amp in outputs:
        yield chain[:j]+(mid,)+chain[j+1:], amp


@lru_cache(maxsize=128)
def reordered_transform(left, right):
    """Return P, Q, G such that Q G P.T is the original signed transform.

    P uses the *grouped* orbit coordinates pulled back to the original
    permutations. Q uses the *original* chain coordinates. The columns
    of G therefore need not have the same order or phase as an unsorted
    grid on the original runs.
    """
    l, gl, sl = stable_schedule(left, 1)
    r, gr, sr = stable_schedule(right, -1)
    p, _, grid = signed_transform(l, r)
    pulled = p[permutation_rows(gl, gr)]
    labels, q = path_basis(l, r)
    for side, schedule in enumerate((sl, sr)):
        for j in reversed(schedule):
            runs = (l, r)[side]
            changed = runs[:j]+(runs[j+1], runs[j])+runs[j+2:]
            if side == 0:
                l = changed
            else:
                r = changed
            new_labels, q = path_basis(l, r)
            pos = {label: i for i, label in enumerate(new_labels)}
            updated = np.zeros((len(new_labels), grid.shape[1]))
            for i, pair in enumerate(labels):
                for chain, weight in _exchange_step(runs, j, pair[side]):
                    key = (pair[0], chain) if side else (chain, pair[1])
                    updated[pos[key]] += weight*grid[i]
            grid, labels = updated, new_labels
    if l != left or r != right:
        raise AssertionError("the reversed exchanges did not restore the two run orders")
    return pulled, q, grid
