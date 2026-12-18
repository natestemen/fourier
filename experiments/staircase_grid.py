"""Dense all-column check of the two-stage dyadic Young grid.

The branches sum over saved chunk shapes and indices. Permutations are
literally relabeled on input, whereas undoing the grouping on output
uses both Young representations. Only the matrix units at the switch
act on a partial frontier. The small reference expands after each run
pair and does not estimate the cost of a compressed circuit.
"""

from functools import lru_cache
from itertools import permutations, product
from math import factorial

import numpy as np

if __package__:
    from .band_grid import _cross, _cut, _fourier_rows, _seed, _units
    from .pieri_stream import transpose
    from .reordered_grid import permutation_rows
    from .seed_both import _actions
    from .streaming_induction import partitions, tableaux
    from .strip_lift import representation
else:
    from band_grid import _cross, _cut, _fourier_rows, _seed, _units
    from pieri_stream import transpose
    from reordered_grid import permutation_rows
    from seed_both import _actions
    from streaming_induction import partitions, tableaux
    from strip_lift import representation


def _bands(shape):
    """The j-th band consists of the complete rows 2^j through 2^(j+1)-1."""
    for j in range(len(shape).bit_length()):
        first = (1 << j) - 1
        yield j, first, shape[first:2*first+1]


def _chunk_seed(shape, sign):
    word = tuple(first + row for _, first, part in _bands(shape)
                 for row in tableaux(part)[_seed(part, sign)])
    return tableaux(shape).index(word)


def grouped_axis(shapes, right):
    """Return the moved bands and the zero-based old-to-new position map."""
    original = []
    offset = 0
    for shape in shapes:
        for key, _, part in _bands(shape):
            original.append((key, offset, part))
            offset += sum(part)
    moved = []
    order = [None]*offset
    cursor = 0
    for key, old, part in sorted(original, key=lambda item: item[0], reverse=not right):
        moved.append((key, cursor, part))
        size = sum(part)
        order[old:old+size] = range(cursor, cursor+size)
        cursor += size
    return tuple(moved), tuple(order)


@lru_cache(maxsize=16)
def _chunk_units(n, start, size, right):
    """Save in the initial seed and restore directly from the opposite seed."""
    source, target = _actions(n, start, size, right)
    initial = 1 if right else -1
    entries = []
    for part in partitions(size):
        shape = tuple(part)
        first, last = (_chunk_seed(shape, s) for s in (initial, -initial))
        reps = np.array([representation(shape, g) for g in permutations(range(1, size+1))])
        weights = reps * (len(tableaux(shape))/factorial(size))
        save = np.einsum('gj,gab->jab', weights[:, first], source)
        restore = np.einsum('gj,gba->jab', weights[:, last], target)
        entries.extend((shape, a, b) for a, b in zip(save, restore))
    return entries


def _side(n, chunks, right):
    eye = np.eye(factorial(n))
    branches = [((), eye, eye)]
    start = 0
    for size in chunks:
        units = _chunk_units(n, start, size, right)
        branches = [(shapes+(shape,), save @ a, b @ restore)
                    for shapes, a, b in branches for shape, save, restore in units]
        start += size
    return [(grouped_axis(shapes, right), a, b) for shapes, a, b in branches]


@lru_cache(maxsize=128)
def _undo(image, domain):
    """The inverse acts on both tableau indices in the direct Fourier basis."""
    n = len(image)
    answer = np.zeros((factorial(n),)*2)
    start = 0
    for part in partitions(n):
        shape = tuple(part)
        left, right = (representation(shape, tuple(i+1 for i in order))
                       for order in (image, domain))
        block = np.kron(left, right).T
        end = start+len(block)
        answer[start:end, start:end] = block
        start = end
    return answer


def _epoch(heights, state, image, domain, sign):
    # Descending row keys and ascending column keys make j > k a NW ideal.
    for k, y0, col in domain:
        for j, x0, row in image:
            if (j > k) != (sign == -1):
                continue
            y = y0
            for width in (transpose(col) if sign == 1 else col):
                x = x0
                for height in (row if sign == 1 else transpose(row)):
                    heights, op = _cross(heights, x, height, y, width, sign)
                    state = op @ state
                    x += height
                y += width
    return heights, state


def staircase_transform(left, right, *, omit_switch=False, omit_undo=False):
    """Return the full matrix and worst saved-branch change of norm."""
    n = sum(left)
    if not n or sum(right) != n or min(left+right) < 1:
        raise ValueError("positive chunk sizes with equal total required")
    result = np.zeros((factorial(n),)*2)
    empty = (0,)*n
    # The frontier's empty-cut order is the lexicographic permutation order.
    assert _cut(empty).basis == tuple((tuple(enumerate(p, 1)), ((),))
                                      for p in permutations(range(1, n+1)))
    final = _fourier_rows(n)
    leak = 0.
    for a, b in product(_side(n, left, False), _side(n, right, True)):
        (image, gl), save_l, restore_l = a
        (domain, gr), save_r, restore_r = b
        state = (save_l @ save_r)[np.argsort(permutation_rows(gl, gr))]
        initial = np.linalg.norm(state)
        heights, state = _epoch(empty, state, image, domain, -1)
        if not omit_switch:
            for side, bands, sign in ((False, image, -1), (True, domain, 1)):
                for _, start, shape in bands:
                    old, new = _seed(shape, sign), _seed(shape, -sign)
                    if old != new:
                        state = _units(heights, start, side, shape)[new, old] @ state
        leak = max(leak, abs(initial-np.linalg.norm(state)))
        heights, state = _epoch(heights, state, image, domain, 1)
        assert heights == (n,)*n
        state = state[final]
        if not omit_undo:
            state = _undo(gl, gr) @ state
        state = restore_l @ (restore_r @ state)
        leak = max(leak, abs(initial-np.linalg.norm(state)))
        result += state
    return result, leak
