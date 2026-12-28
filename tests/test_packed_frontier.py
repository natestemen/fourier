"""Independent checks of dyadic volume, ragged paths and offline routing."""

from collections import Counter
from itertools import product
from pathlib import Path
from random import Random
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from packed_frontier import bands, phase, ranked_bands, rotate_events  # noqa: E402


def partitions(n, largest=None):
    if not n:
        yield ()
    else:
        for x in range(min(n, largest or n), 0, -1):
            for tail in partitions(n-x, x):
                yield (x,) + tail


def test_rank_caps_and_dyadic_volume():
    for w in (1, 2, 3, 4, 7, 8, 9, 13, 16, 32):
        for n in range(min(w, 16)+1):
            for shape in partitions(n):
                groups = bands(shape, w)
                assert sum(groups, ()) == shape
                assert sum((1 << j)*g[0] for j, g in enumerate(groups) if g) <= 2*n
                order = ranked_bands(shape, w)
                assert sorted(j for j, _, _ in order) == list(range(w.bit_length()))
                assert [(-mass, j) for j, mass, _ in order] == sorted(
                    (-sum(g), j) for j, g in enumerate(groups))
                for rank, (j, mass, cap) in enumerate(order, 1):
                    assert sum(groups[j]) == mass <= cap == w//rank
    with pytest.raises(ValueError):
        bands((1, 2), 3)


def verify_phase(images, domains, w, second):
    p = phase(images, domains, w, second)
    r, q = len(p.rows), len(p.columns)
    assert sum(x.length for x in p.rows) == sum(map(sum, images))
    assert sum(x.length for x in p.columns) == sum(map(sum, domains))
    assert [(-x.band, x.chunk, x.index) for x in p.rows] == sorted(
        (-x.band, x.chunk, x.index) for x in p.rows)
    assert [(x.band, x.chunk, x.index) for x in p.columns] == sorted(
        (x.band, x.chunk, x.index) for x in p.columns)
    assert sorted(p.initial) == list(range(r+q))
    path = list(p.initial)
    # Read the relative orders independently of the emitter's path formula.
    offsets = {edge: i for i, edge in enumerate(path)}
    for i, row in enumerate(p.rows):
        for j, col in enumerate(p.columns):
            assert (offsets[r+j] < offsets[i]) == (second and row.band > col.band)
    pos = 0
    seen = set()
    counts = Counter()
    for step in p.steps:
        if step.direction:
            assert step.direction in (-1, 1)
            assert step.ids == (path[min(pos, pos+step.direction)],)
            pos += step.direction
            assert 0 <= pos <= len(path)
        else:
            i, j = step.ids
            assert tuple(path[pos-1:pos+1]) == (i, j)
            assert (i, j) not in seen
            seen.add((i, j))
            counts[p.rows[i].chunk, p.columns[j-r].chunk] += 1
            path[pos-1], path[pos] = path[pos], path[pos-1]
    assert pos == r+q and tuple(path) == p.final
    assert len(p.steps) <= 3*len(seen) + r+q
    assert seen == {(i, r+j) for i, row in enumerate(p.rows)
                    for j, col in enumerate(p.columns)
                    if (row.band <= col.band) == second}
    if second:
        assert path == list(range(r, r+q)) + list(reversed(range(r)))
    else:
        assert p.initial == tuple(reversed(range(r))) + tuple(range(r, r+q))
    return counts


def test_all_small_shapes_and_two_phase_volume():
    w = 7
    shapes = [shape for n in range(w+1) for shape in partitions(n)]
    for a, b in product(shapes, repeat=2):
        first, second = [verify_phase([a], [b], w, flag) for flag in (False, True)]
        assert first[0, 0] <= 2*sum(a) and second[0, 0] <= 4*sum(b)
        assert first[0, 0] + second[0, 0] <= 8*w


def test_padding_and_conversion_are_per_region():
    t = 10
    w = 1 << t
    diagonal = 0
    for j in range(t):
        rectangle = (w >> (j+1),) * (2 << j)
        p = phase([rectangle], [rectangle], w, second=True)
        cells = [step.ids for step in p.steps if not step.direction]
        assert len(cells) <= 4*w
        count = sum(p.rows[i].band == p.columns[k-len(p.rows)].band == j
                    for i, k in cells)
        assert count == w//2
        diagonal += count
    assert diagonal == t*w//2 > 4*w  # padding diagonal bands independently

    p = phase([(w,)], [(1,)*w], w, second=True)
    full_lengths = [run.length for run in p.rows + p.columns]
    assert sum(full_lengths) == 2*w
    per_meeting = sum(full_lengths[i] for step in p.steps if not step.direction
                      for i in step.ids)
    assert per_meeting == (t+2)*w


def test_each_pair_of_singletons_covered_once_across_the_switch():
    images = [(7, 5, 3, 2, 1), (), (3, 2, 2, 1)]
    domains = [(4, 4, 1), (2,)*5, (1,)*7]
    w = 18

    def cells(shapes, run, horizontal):
        first = (1 << run.band)-1
        group = shapes[run.chunk][first:2*first+1]
        return [(run.chunk, first+i, j) for i, length in enumerate(group)
                for j in range(length) if (i if horizontal else j) == run.index]

    covered = Counter()
    for second in (False, True):
        p = phase(images, domains, w, second)
        for step in p.steps:
            if step.direction:
                continue
            i, j = step.ids
            row, col = p.rows[i], p.columns[j-len(p.rows)]
            left = cells(images, row, second)
            right = cells(domains, col, not second)
            assert (len(left), len(right)) == (row.length, col.length)
            covered.update(product(left, right))
    assert len(covered) == sum(map(sum, images)) * sum(map(sum, domains))
    assert set(covered.values()) == {1}


def test_many_chunks_with_empty_and_ragged_bands():
    rng = Random(808)
    for w in (1, 7, 21, 50, 128):
        shapes = [(w,), (1,)*w, ()]
        for _ in range(4):
            values = Counter(rng.randrange(1, 17) for _ in range(rng.randrange(w+1)))
            shapes.append(tuple(sorted(values.values(), reverse=True)))
        other = shapes[::-1]
        first, second = [verify_phase(shapes, other, w, flag) for flag in (False, True)]
        for a, b in product(range(len(shapes)), repeat=2):
            assert first[a, b] <= 2*sum(shapes[a])
            assert second[a, b] <= 4*sum(other[b])
            assert first[a, b] + second[a, b] <= 8*w


def reference(bank, events):
    answer = list(bank)
    for event in events:
        keys = [i for start, end in event for i in range(start, end)]
        for x, y in zip(keys, keys[1:]):
            answer[x], answer[y] = answer[y], answer[x]
    return answer


def test_routing_repeated_addresses_changes_payload_on_return():
    rng = Random(411)
    for size in (1, 3, 5, 16, 33, 68):
        # Opaque payloads ensure sorting reads only the immutable IDs.
        bank = [object() for _ in range(size)]
        for width in (1, 2, 4, 7, 35):
            slots = 57
            empty, expected_trace = rotate_events(bank, [], width, slots)
            assert empty == bank
            for count in (0, 1, 39, slots):
                events = []
                for _ in range(count):
                    keys = rng.sample(range(size), rng.randint(0, min(width, size)))
                    events.append(tuple((key, key+1) for key in keys))
                output, trace = rotate_events(bank, events, width, slots)
                assert output == reference(bank, events)
                assert trace == expected_trace
                inverse = [tuple(reversed(event)) for event in reversed(events)]
                assert rotate_events(output, inverse, width, slots)[0] == bank
                # Each depth touches O(slots*width + size) tokens even when
                # the last tile contains mostly empty events.
                levels = Counter()
                for capacity, scale in trace:
                    levels[scale] += capacity
                assert max(levels.values()) <= 2*(slots*width + size)


def test_route_physical_step_spans():
    arms = [(8, 6, 4, 3, 2, 1), (3, 3, 1), (), (14,)]
    for second in (False, True):
        p = phase(arms, arms[::-1], 24, second)
        for cap in (1, 3, 8):
            bank = list(range(2*sum(map(sum, arms))))
            events = p.spans(cap)
            assert all(sum(b-a for a, b in e) <= 2*cap for e in events)
            answer, _ = rotate_events(bank, events, 2*cap, len(events)+5)
            assert answer == reference(bank, events)
            assert answer != bank


@pytest.mark.parametrize("event", [((1, 4),), ((-1, 2),), ((0, 2), (1, 2))])
def test_invalid_span_or_alias(event):
    with pytest.raises(ValueError):
        rotate_events(list(range(3)), [event], 3, 4)
