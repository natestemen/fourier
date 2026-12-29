"""Check public integer clock bounds against actual small seed schedules."""
from collections import Counter
from functools import lru_cache
from itertools import product

from experiments import packed_pulses as packed
from experiments.qft_qualtran.tight_clock import _pack, _profile, adaptive, balanced, limits
from experiments.slab_crossover import ranked_caps


@lru_cache(maxsize=None)
def partitions(n, cap):
    if not n:
        return ((),)
    return tuple((i,)+tail for i in range(1, min(n, cap)+1)
                 for tail in partitions(n-i, i))


def test_small_clocks():
    for w in range(1, 5):
        seeds = tuple(shape for n in range(w+1) for shape in partitions(n, n))
        for horizontal, vertical in product(product(seeds, repeat=2), repeat=2):
            n = max(sum(map(sum, horizontal)), sum(map(sum, vertical)))
            if n <= 2*(w-1) or n < 2:
                continue
            for second, q, moves in product((False, True), (1, 2), (1, 3, n+1)):
                actual = packed.directory(horizontal, vertical, w, q, moves, second)
                new = limits(n, 2, q, moves, second)
                old = packed.limits(n, 2, q, moves, second)
                assert actual.ticks <= new.pulses <= old.pulses
                assert actual.cells <= new.cells <= old.cells


def test_column_profile_and_knapsack():
    for w in range(1, 15):
        shapes = partitions(w, w)
        for second, q in product((False, True), (1, 2, 3, 4)):
            values = []
            for a in range(1, w+1):
                rect = tuple((min(w, (2*r if second else r)-1),
                              (min(a-r+1, r)-1)//q)
                             for j in range(a.bit_length()) for r in (1 << j,))
                reward = max(sum(1+min(f, (u-1)//q) for z, f in rect for u in shape[:z])
                             for shape in shapes)
                assert sum(_profile(rect, w, q)[-1]) == reward
                values.append(reward)
            assert _pack(w, tuple(enumerate(values, 1))) == max(
                sum(values[x-1] for x in s) for s in shapes)


def test_five_chunk_bound():
    for moves, expected in ((4, 406805), (10001, 334125)):
        both = [limits(10000, 5, 32, moves, second) for second in (False, True)]
        assert sum(x.pulses for x in both) == expected
        assert sum(x.cells for x in both) == 296775


def _verify(clock, images, domains):
    w = clock.paths[0][-1]
    left, right = balanced(clock, images, domains)
    keys = [key for key, _ in left+right]
    assert sorted(keys) == list(range(len(keys)))
    assert list(left) == sorted(left, reverse=True)
    assert list(right) == sorted(right)
    slots = sorted((min(r, w//j-r+1) for i in range(w.bit_length())
                    for r in [1 << i] for j in range(1, w//r+1)), reverse=True)
    vertical = {}
    for axis, seeds in [(left, images), (right, domains)]:
        for c, shape in enumerate(seeds):
            runs, areas, rows = [], [], []
            for key, band in sorted(axis, key=lambda item: item[1].offset):
                if band.chunk != c:
                    continue
                assert band.offset == len(rows)
                rows.extend(band.rows)
                if len(band.rows) > 1 and band.rows[0] > 1:
                    areas.append(sum(band.rows))
                cols = Counter()
                for i, u in enumerate(band.rows):
                    v = band.rows[i+1] if i+1 < len(band.rows) else 0
                    if u > v:
                        cols[i+1] = u-v
                runs.extend(cols.elements())
                vertical[key] = cols
            assert tuple(rows) == shape
            for used, caps in [(runs, slots), (areas, ranked_caps(w))]:
                assert len(used) <= len(caps)
                assert all(x <= c for x, c in zip(sorted(used, reverse=True), caps))

    ticks = [0, 0]
    for (i, a), (j, b) in product(left, right):
        h, v = (b, i) if i > j else (a, j)
        for length, count in Counter(h.rows).items():
            for size, reps in vertical[v].items():
                ticks[i < j] += count*reps*(1+(min(length, size)-1)//clock.q)
    assert max(ticks) <= clock.pulses


def test_balanced_small_exhaustive():
    for w in (1, 2, 3, 4):
        seeds = tuple(shape for n in range(w+1) for shape in partitions(n, n))
        for q in (1, 2):
            clock = adaptive(2*w, 2, q, 2*w+1)
            for images, domains in product(product(seeds, repeat=2), repeat=2):
                _verify(clock, images, domains)


def test_adaptive_wide():
    assert adaptive(10000, 5, 32, 4) is None
    for q, rich in ((20, False), (24, False), (32, False), (20, True), (24, True)):
        clock = adaptive(10000, 5, q, 10001, richer=rich)
        assert clock.control > 0
        if rich:
            assert clock.pulses < adaptive(10000, 5, q, 10001).pulses
        if q == 32:
            assert clock.pulses < 140000
        rectangle = ((30,)*64+(1,)*80,)*5
        varied = ((1,)*2000, (2000,), (2,)*1000, tuple(range(62, 0, -1)), (80,)*25)
        for images, domains in product([rectangle, varied], repeat=2):
            _verify(clock, images, domains)


def test_integer_certificate():
    # Replay the rounded certificate on *every* column height without the LP.
    for q in (22, 23, 24):
        clock = adaptive(10000, 5, q, 10001, richer=True)
        w = 2000
        deltas = [0]*(w+1)
        for path, weight in zip(clock.paths, clock.weights, strict=True):
            assert weight > 0 and path[0] == 0 and path[-1] == w
            for p, e in zip(path, path[1:]):
                assert p < e and (e == 1 or e-p <= 2*p)
                deltas[p+1] += weight*q*(p+e)
                if e-p > q:
                    deltas[p+q+1] += weight*2*w
        total = 0
        for a in range(1, w+1):
            total += deltas[a]
            assert total <= clock.ratio*sum(clock.weights)*2*q*a
        assert int(25*w*clock.ratio+w) == clock.pulses
