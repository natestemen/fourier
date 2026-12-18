"""Both ragged regions, one signed shuffle per run and no intermediate expansion."""
from collections import defaultdict
from itertools import accumulate, permutations, product
from math import perm, sqrt
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from band_grid import _cut, _weight
from double_pieri import cell
from strip_lift import digits


def _blocks(lengths):
    ends = tuple(accumulate(lengths, initial=0))
    return tuple(tuple(range(a+1, b+1)) for a, b in zip(ends, ends[1:]))


def _embedding(rows, cols, reaches, stop, sign):
    """Expand a compressed cut into the entire ordinary boundary basis."""
    r, c = _blocks(rows), _blocks(cols)
    heights = tuple(sum(rows[:a]) for a, size in zip(reaches, cols) for _ in range(size))
    cut = _cut(heights)
    row_of = {x: i for i, group in enumerate(r) for x in group}
    col_of = {x: i for i, group in enumerate(c) for x in group}
    # Read the staircase from the SW, keeping the order within each run.
    order = []
    h = len(rows)
    for j, height in enumerate(reaches):
        order.extend((False, i) for i in reversed(range(height, h)))
        order.append((True, j))
        h = height
    order.extend((False, i) for i in reversed(range(h)))

    vectors = {}
    for index, (edges, path) in enumerate(cut.basis):
        exterior, table = [], set()
        partners = {}
        for d, x in edges:
            i, j = row_of[x], col_of[d]
            if i >= stop[j]:
                exterior.append((d, x))
                partners[False, x] = partners[True, d] = None
            elif (i, j) in table:
                break  # the opposite characters forbid two hits
            else:
                table.add((i, j))
                partners[False, x], partners[True, d] = j, i
        else:
            offset, coefficient, chain = 0, 1., [path[0]]
            for side, run in order:
                letters = (c if side else r)[run]
                sigma = -sign if side else sign
                # Exterior endpoints are holes. Old slots precede hits
                # in the canonical placement, then partners in sweep order.
                layout = [partners.get((side, x), -1) for x in letters]
                active = [a for a in layout if a is not None]
                old = active.count(-1)
                inversions = sum(x > y for k, y in enumerate(active) for x in active[:k])
                segment = path[offset:offset+old+1]
                coefficient *= sigma**inversions/sqrt(perm(len(active), len(active)-old))
                coefficient *= _weight(segment if side else segment[::-1], sigma)
                offset += old
                chain.append(path[offset])
            assert offset+1 == len(path)
            if coefficient:
                key = tuple(exterior), tuple(chain), frozenset(table)
                vectors.setdefault(key, np.zeros(len(cut.basis)))[index] = coefficient
    assert vectors
    matrix = np.stack(list(vectors.values()), axis=1)
    np.testing.assert_allclose(matrix.T @ matrix, np.eye(len(vectors)), atol=1e-14, rtol=0)
    return cut, vectors


@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('start,stop', [
    ((0, 0, 0), (3, 2, 1)), ((3, 2, 1), (3, 3, 3)),
    ((2, 1, 0), (3, 2, 2)), ((2, 0, 0), (2, 2, 1)),
])
def test_compressed_region_against_full_singleton_transform(start, stop, sign):
    rows, cols = (2, 2, 1), (2, 1, 2)
    before, incoming = _embedding(rows, cols, start, stop, sign)
    after, outgoing = _embedding(rows, cols, stop, stop, sign)
    ordinary = after.matrix @ before.matrix.T
    for (exterior, chain, hits), vector in incoming.items():
        states = {chain: 1.}
        for j, (lo, hi) in enumerate(zip(start, stop)):
            for i in range(lo, hi):
                mid = len(rows)-i+j
                nxt = defaultdict(float)
                for path, amp in states.items():
                    a, base, b = path[mid-1:mid+2]
                    for end, factor in cell(base, a, b, int((i, j) in hits), sign, -sign):
                        nxt[path[:mid]+(end,)+path[mid+1:]] += factor*amp
                states = nxt
        actual = sum(amp*outgoing[exterior, path, frozenset()] for path, amp in states.items())
        # Compare before any projection of the independent singleton answer.
        np.testing.assert_allclose(actual, ordinary @ vector, atol=2e-14, rtol=0)


def test_old_first_injections_need_only_a_suffix_of_uniform_ranks():
    for size in range(7):
        labels = tuple(range(1, size+1))
        for old in range(size+1):
            ranks = []
            for partners in permutations(labels, size-old):
                prefix = tuple(i for i in labels if i not in partners)
                word = tuple(digits(prefix+partners))
                assert word[:old] == labels[:old]
                ranks.append(word[old:])
            assert sorted(ranks) == list(product(*(range(1, i+1) for i in labels[old:])))
