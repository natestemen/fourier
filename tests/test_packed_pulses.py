"""Replay the packed sweep using only physical path indices and seed shapes."""
from functools import lru_cache
from itertools import product
from math import isqrt
from random import Random

import pytest

from experiments.packed_pulses import Pulse, _reward, decode, directory, limits, program


@lru_cache(None)
def _partitions(n, cap=None):
    if not n:
        return ((),)
    h = n if cap is None else min(n, cap)
    return tuple((x,)+tail for x in range(1, h+1) for tail in _partitions(n-x, x))


def _score(shape, rects, q):
    return sum(1+min(f, (h-1)//q) for z, f in rects for h in shape[:z])


def test_nested_and_partial_rectangle_rewards():
    # Extending the last height past the previous one must count its
    # entire union, including the extra height over earlier columns.
    for shape, w, q, rects, score in [
        ((3, 3, 3), 10, 2, [(1, 0), (3, 1)], 7),
        # Dropping one first box can buy the last full block even
        # when the average value per extra box is at most one.
        ((3, 3, 1), 7, 2, [(2, 1), (4, 1)], 9),
    ]:
        assert _score(shape, rects, q) == score
        assert _reward(rects, w, q) >= score
    for w in range(1, 15):
        for q, second in product(range(1, 5), (False, True)):
            previous = []
            for j in range(w.bit_length()):
                r = 1 << j
                z = min(w, (2*r if second else r)-1)
                for f in range(1+(min(r, w-r+1)-1)//q):
                    rects = previous+[(z, f)]
                    score = max(_score(shape, rects, q) for shape in _partitions(w))
                    assert _reward(rects, w, q) >= score
                previous.append((z, (r-1)//q))


def _replay(images, domains, width, q, moves, second):
    data = program(images, domains, width, q, moves, second)
    path = list(data.initial)
    n = sum(map(sum, images))
    assert sum(map(sum, domains)) == n
    cap = 1+(isqrt(1+8*n)-1)//2
    h = len(data.rows)
    pos = hit = offset = 0
    seen = set()
    for run in data.lead:
        assert path[pos] == run
        pos += 1
    for pulse in data.pulses:
        if pulse.active:
            assert 0 < pos < len(path)
            assert path[pos-1:pos+1] == [pulse.row, pulse.column]
            assert pulse.hit == hit and pulse.offset == offset
            assert pulse.first == (offset == 0)
            i, j = pulse.row, pulse.column-h
            particles = min(data.rows[i].length, data.columns[j].length, cap)
            assert pulse.last == (offset+q >= particles)
            if pulse.last:
                assert (i, j) not in seen
                seen.add((i, j))
                offset = 0
                hit += 1
                path[pos], path[pos-1] = path[pos-1], path[pos]
            else:
                offset += q
                assert not pulse.step_back and not pulse.rewind
            if pulse.step_back:
                pos -= 1
                assert path[pos] == pulse.column
        else:
            assert offset == 0 and not pulse.step_back
        assert len(pulse.rewind) <= moves
        for run in pulse.rewind:
            assert path[pos] == run
            pos += 1
    for run in data.tail:
        assert path[pos] == run
        pos += 1
    allowed = {(i, j) for i, row in enumerate(data.rows)
               for j, col in enumerate(data.columns) if row.band < col.band+int(second)}
    assert allowed == seen
    assert len(seen) == hit and offset == 0
    assert pos == len(path) and tuple(path) == data.final
    bound = limits(n, len(images), q, moves, second)
    assert bound.cells >= hit and bound.pulses >= len(data.pulses)


def test_replay_all_pairs_of_two_chunk_partitions_through_width_four():
    for width in range(1, 5):
        chunks = tuple(product(_partitions(width), repeat=2))
        for img, dom in product(chunks, repeat=2):
            for second, q, moves in product([False, True], {1, 2, width}, [1, 3]):
                _replay(img, dom, width, q, moves, second)


def test_ragged_chunks_and_many_rewinds():
    rng = Random(518)
    for _ in range(150):
        m = rng.randint(2, 8)
        n = rng.randint(m, 18*m)
        width = (n+m-1)//m

        def shapes():
            return tuple(rng.choice(_partitions(n//m + int(j < n % m))) for j in range(m))

        img, dom = shapes(), shapes()
        for second in (False, True):
            _replay(img, dom, width, rng.randint(1, width), rng.randint(1, 8), second)


def _decode_check(images, domains, w, q, moves, second):
    ref = program(images, domains, w, q, moves, second)
    d = directory(images, domains, w, q, moves, second)
    assert len(d.row_blocks) == len(ref.rows)
    assert len(d.columns) == len(ref.columns)
    assert d.ticks == len(ref.pulses)
    assert d.cells == sum(p.first for p in ref.pulses)
    assert sum(col.c-col.a for col in d.columns) == d.cells
    assert sum(col.useful for col in d.columns) == sum(p.active for p in ref.pulses)
    assert sum(col.gap for col in d.columns) == sum(len(p.rewind) for p in ref.pulses)
    blank = Pulse(-1, -1, -1, 0, False, False, False, ())
    # Query in reverse and interleave padded ticks. No progress state
    # can be used to recover offsets or remaining rewind edges.
    assert decode(d, d.ticks) == blank
    for t in reversed(range(d.ticks)):
        assert decode(d, t) == ref.pulses[t]
    assert decode(d, d.ticks+99) == blank
    return d


def test_history_free_directory_and_inactive_ticks():
    one = ((4,), (4,))
    tall = ((1,)*4, (1,)*4)
    empty = _decode_check(one, one, 4, 1, 1, False)
    assert empty.ticks == empty.cells == 0 and len(empty.columns) == 8
    assert not any(c.useful for c in empty.columns)
    with pytest.raises(ValueError):
        decode(empty, -1)
    # The all-zero-axis case also has no slots in either metadata list.
    absent = _decode_check(((), ()), ((), ()), 4, 3, 2, True)
    assert absent.columns == absent.row_blocks == ()
    a = _decode_check(tall, tall, 4, 1, 1, True)
    assert any(not decode(a, t).active and decode(a, t).rewind for t in range(a.ticks))
    b = _decode_check(tall, one, 4, 1, 1, False)
    assert b.columns[-1].useful == 0
    assert any(decode(b, t).offset > 0 for t in range(b.ticks))


def test_decode_at_ragged_commands_and_column_boundaries():
    rng = Random(120)
    for _ in range(75):
        m = rng.randint(2, 5)
        n = rng.randint(m, 13*m)
        w = (n+m-1)//m

        def shapes():
            return tuple(rng.choice(_partitions(n//m + int(j < n % m))) for j in range(m))

        img, dom = shapes(), shapes()
        for second in (False, True):
            _decode_check(img, dom, w, rng.randint(1, 4), rng.randint(1, 6), second)


def test_partner_orders_and_ports_match_the_original_staircase():
    from experiments.packed_frontier import phase

    def at_edges(path, h, v, switch):
        def rename(j):
            if not switch:
                return j
            return h+j if j < v else j-v
        return tuple(map(rename, reversed(path) if switch else path))

    rng = Random(1638)
    for _ in range(80):
        w = rng.randint(1, 12)
        m = rng.randint(2, 6)
        img, dom = [tuple(rng.choice(_partitions(w)) for _ in range(m)) for _ in range(2)]
        for second in (False, True):
            original = phase(img, dom, w, second)
            packed = program(img, dom, w, 3, 4, second)
            h, v = len(packed.rows), len(packed.columns)
            assert (packed.rows, packed.columns) == (
                (original.rows, original.columns) if second else (original.columns, original.rows))
            assert packed.initial == at_edges(original.initial, h, v, not second)
            assert packed.final == at_edges(original.final, h, v, not second)
            before = [at_edges(t.ids, h, v, not second) for t in original.steps if len(t.ids) == 2]
            after = [(p.row, p.column) for p in packed.pulses if p.first]
            for j in range(h+v):
                assert [x for x in before if j in x] == [x for x in after if j in x]
