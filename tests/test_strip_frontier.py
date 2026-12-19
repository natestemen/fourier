from itertools import combinations

from experiments.open_cell_cost import toggles
from experiments.strip_frontier import intervals, last_box, step, transpose


def partitions(n, cap):
    if n == 0:
        yield ()
    for x in range(1, min(n, cap)+1):
        for rest in partitions(n-x, x):
            yield (x,)+rest


def conjugate(shape):
    return tuple(sum(c <= x for x in shape) for c in range(1, max(shape, default=0)+1))


def test_every_strip_through_nine_boxes():
    n = 9
    for size in range(n+1):
        for outer in partitions(size, n):
            upper = toggles(outer, n)
            assert transpose(upper, n) == toggles(conjugate(outer), n)
            for v in (False, True):
                target = conjugate(outer) if v else outer
                # Subtract an arbitrary subset of columns' bottom boxes
                # in the target diagram, retaining only legal shapes.
                heights = conjugate(target)
                for degree in range(len(heights)+1):
                    for which in combinations(range(len(heights)), degree):
                        short = [h-int(i in which) for i, h in enumerate(heights)]
                        if any(a < b for a, b in zip(short, short[1:])):
                            continue
                        inner = tuple(x for x in short if x) if v else conjugate(short)
                        lower = toggles(inner, n)
                        data = intervals(lower, upper, n, v)
                        assert all(l[1] < r[0] for l, r in zip(data, data[1:]))
                        assert sum(b-a for a, b, _ in data) == degree
                        walker = upper
                        found = set()
                        for a, b, row in data:
                            for value in range(b, a, -1):
                                box = last_box((a, value, row), n, v)
                                found.add(box)
                                walker = step(walker, n, *box)
                        assert walker == lower
                        expected = {(heights[i], i+1) for i in which}
                        assert found == ({(j, i) for i, j in expected} if v else expected)
