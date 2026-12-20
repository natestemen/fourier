"""Checks for the reversible row and column RSK construction."""

from bisect import bisect_left
from itertools import permutations
from random import Random

import pytest

from experiments import reversible_rsk as rr


def ordinary(word):
    """Direct online Schensted insertion, independent of row peeling."""
    p, q = [], []
    for x, y in enumerate(word, 1):
        for j, line in enumerate(p):
            i = bisect_left(line, y)
            if i == len(line):
                line.append(y)
                q[j].append(x)
                break
            line[i], y = y, line[i]
        else:
            p.append([y])
            q.append([x])
    return tuple(map(tuple, p)), tuple(map(tuple, q))


@pytest.mark.parametrize("n", range(8))
def test_all_short_words(n):
    for word in permutations(range(1, n+1)):
        points = tuple(enumerate(word, 1))
        assert rr.unrow(*rr.row(points)) == points
        p, q = ordinary(word)
        assert rr.forward(word) == (p, q)
        assert rr.inverse(p, q) == word


def test_gaps_in_both_alphabets_and_adversarial_rows():
    rng = Random(28)
    for n in [1, 13, 61, 257]:
        x = sorted(rng.sample(range(1, 10*n), n))
        values = rng.sample(range(1, 10*n), n)
        for y in [values, sorted(values), sorted(values, reverse=True)]:
            points = tuple(zip(x, y, strict=True))
            assert rr.unrow(*rr.row(points)) == points
            ranks = sorted(rr.ranked(points))
            assert [d for _, _, d in ranks] == [
                1+max((d for j, v, d in ranks if j < i and v < w),
                      default=0) for i, w in points]


def test_all_fat_hook_splits():
    rng = Random(460)
    for n in [8, 31, 112]:
        word = tuple(rng.sample(range(1, n+1), n))
        p, q = ordinary(word)
        for a in range(len(p)+1):
            b = len(p[a]) if a < len(p) else 0
            assert rr.forward(word, (a, b)) == (p, q)
            assert rr.inverse(p, q, (a, b)) == word


@pytest.mark.parametrize("word", [
    tuple(range(1, 302)), tuple(range(301, 0, -1)),
    tuple(16*i+j for i in reversed(range(16)) for j in range(1, 17)),
    tuple(16*i+j for j in reversed(range(1, 17)) for i in range(16)),
])
def test_long_thin_and_square_inputs(word):
    p, q = ordinary(word)
    assert rr.forward(word) == (p, q)
    assert rr.inverse(p, q) == word
