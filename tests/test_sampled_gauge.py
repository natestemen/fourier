"""Check the 4 by 4 gauge on exact coefficients, without building a colored tensor."""
from collections import Counter
from functools import cache
from itertools import combinations, permutations

import pytest


# A product of four unnormalized determinant columns in consecutive groups of sites.
EPSILON = {word: (-1)**sum(a > b for a, b in combinations(word, 2))
           for word in permutations(range(1, 5))}
ROOTS = tuple(combinations(range(1, 5), 2))


def raising_coefficient(word):
    """Return <word|H|det^4> as an integer combination of increasing gamma blades."""
    result = Counter()
    sites = list(word)

    def visit(n, mask, sign):
        if n == 0:
            for start in range(0, 16, 4):
                value = EPSILON.get(tuple(sites[start:start+4]))
                if value is None:
                    return
                sign *= value
            result[mask] += sign
            return
        # Undo the last applied raising. Its gamma is to the LEFT of the
        # remaining word, hence we append the next axis on the right here.
        a, b = ROOTS[n-1]
        for j, color in enumerate(sites):
            if color == a:
                sites[j] = b
                parity = (mask >> (j+1)).bit_count() % 2
                visit(n-1, mask ^ (1 << j), -sign if parity else sign)
                sites[j] = a

    visit(len(ROOTS), 0, 1)
    return result


def add_axis(out, expansion, j, scalar):
    """Accumulate scalar times gamma_j times expansion, from the left."""
    bit = 1 << j
    for mask, coeff in expansion.items():
        sign = -1 if (mask & (bit-1)).bit_count() % 2 else 1
        out[mask ^ bit] += sign * scalar * coeff


def twice_jm_square(word):
    """Evaluate 2 L_16^2 H by two backwards steps of the colored JM sum."""
    coefficient = cache(raising_coefficient)

    def step(output, incoming):
        total = Counter()
        for j in range(15):
            swapped = list(output)
            swapped[j], swapped[-1] = swapped[-1], swapped[j]
            value = incoming(tuple(swapped))
            add_axis(total, value, 15, 1)
            add_axis(total, value, j, -1)
        return total

    return step(word, lambda v: step(v, coefficient))


@pytest.mark.parametrize("word", [
    (1, 1, 2, 3, 1, 2, 1, 2, 1, 2, 3, 1, 1, 2, 3, 4),
    (1, 1, 2, 4, 1, 2, 1, 2, 1, 2, 3, 1, 1, 2, 3, 3),
])
def test_four_row_terminal_coefficient(word):
    # A last color 3 or 4 sees only rows 3 and 4. The corresponding JM
    # squares are 3 and 0, so 2 L^2 H and 6 H - 2 L^2 H separate the rows.
    h = raising_coefficient(word)
    row3 = twice_jm_square(word)
    row4 = Counter({mask: 6*v for mask, v in h.items()})
    row4.subtract(row3)
    assert any(h.values()) and any(row4.values())
    assert any(row3.values()) == (word[-1] == 3)

    # r=6. The two Cholesky rows give A_4=Q_44 and A_3=(Q_33-Q_44)/2.
    # Compare 12 P_i H gamma_16 separately on each row and every spin input.
    for sector, weights in [(row4, {4: 2}), (row3, {3: 1, 4: -1})]:
        expected = Counter()
        for j, color in enumerate(word):
            if color in weights:
                add_axis(expected, sector, j, weights[color])
        actual = Counter({mask ^ (1 << 15): 2*v for mask, v in sector.items()})
        assert expected == actual
