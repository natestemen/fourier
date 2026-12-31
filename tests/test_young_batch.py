"""Finite checks of the signed-sum precision argument in young-batch.md."""

from collections import Counter
from fractions import Fraction
from itertools import product
from math import comb, prod

import pytest


def digit_block(c, length):
    """Digits in positions length through 2*length-1 after the binary point."""
    return int(c * (1 << (2 * length - 1))) % (1 << length)


def powers(value, length, multiplicity, threshold):
    """Return integer slots selected by the quotient and the binary remainder."""
    largest = max(1, threshold // length)
    quotient, remainder = divmod(multiplicity, largest)
    result = [value**largest] * quotient
    while remainder:
        count = remainder & -remainder
        result.append(value**count)
        remainder -= count
    return result


def group_counts(total, lengths, budget):
    """All unique multiplicity guesses for one type."""
    if not lengths:
        if total == 0:
            yield ()
        return
    for count in range(min(total, budget // lengths[0]) + 1):
        for tail in group_counts(total - count, lengths[1:], budget - count * lengths[0]):
            yield (count,) + tail


def signed_numerator(types, budget):
    """Sum the integer weights of all grouped paths at fixed denominator."""
    lengths = [1 << i for i in range(budget.bit_length())]
    threshold = 1 << ((budget // len(types)).bit_length() - 1)
    choices = [list(group_counts(count, lengths, budget)) for _, count in types]
    numerator = 0
    for counts in product(*choices):
        used = sum(k * c for row in counts for k, c in zip(lengths, row))
        if used > budget:
            continue
        slots = []
        coefficient, selector_bits, exponent = 1, 0, 0
        for (value, total), row in zip(types, counts):
            remaining = total
            for k, c in zip(lengths, row):
                selector_bits += remaining
                coefficient *= comb(remaining, c)
                remaining -= c
                exponent += (2 * k - 1) * c
                slots.extend(powers(digit_block(value, k), k, c, threshold))
            assert remaining == 0
        assert selector_bits <= used
        assert exponent <= 2 * used
        positions = [[i for i in range(v.bit_length()) if v & (1 << i)]
                     for v in slots]
        for indices in product(*positions):
            assert sum(indices) <= used
            numerator += coefficient << (2 * budget + sum(indices) - exponent)
    return numerator


@pytest.mark.parametrize("budget", [8, 16, 32])
@pytest.mark.parametrize("sample", [
    [Fraction(3, 8), Fraction(3, 8), Fraction(1, 2)],
    [Fraction(1, 3)] * 3 + [Fraction(1, 5), Fraction(7, 31)],
    [Fraction(1, 7), Fraction(0), Fraction(1, 2)],
])
def test_grouped_paths_equal_ordered_expansion(sample, budget):
    lengths = [1 << i for i in range(budget.bit_length())]
    direct = Fraction(0)
    for assignment in product(lengths, repeat=len(sample)):
        if sum(assignment) <= budget:
            direct += prod(Fraction(digit_block(c, k), 1 << (2 * k - 1))
                           for c, k in zip(sample, assignment))
    grouped = Fraction(signed_numerator(list(Counter(sample).items()), budget),
                       1 << (2 * budget))
    assert direct == grouped
    assert 0 <= prod(sample) - direct <= Fraction(4**len(sample), 1 << (budget // 2))


def test_repeated_hardwired_reads_and_large_blocks():
    for threshold in (2, 4, 8):
        for length in (1, 2, 4, 8, 16):
            for multiplicity in range(17):
                v = (1 << length) - 1
                assert prod(powers(v, length, multiplicity, threshold)) == v**multiplicity


def majority(z, k):
    return sum(comb(2 * k - 1, i) * z**i * (1 - z)**(2 * k - 1 - i)
               for i in range(k, 2 * k))


@pytest.mark.parametrize("answer", [-1, 0, 1])
def test_signed_majority_at_and_outside_probability_interval(answer):
    for size, direction, k in product((20, 32), (-1, 0, 1), range(1, 6)):
        z = answer + Fraction(direction, 1 << size)
        estimate = majority(z * (z + 1) / 2, k) - majority(z * (z - 1) / 2, k)
        assert abs(estimate - answer) <= Fraction(1, 1 << (size * k // 2))
