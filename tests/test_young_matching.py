"""Exact small instances of the determinant transfer in young-matching.md.

Tiny grids use explicitly chosen active rows and repetition codes. They test
the identities independently of the large-grid rate and distance estimates.
"""

from fractions import Fraction
from itertools import combinations, permutations, product
from math import comb, factorial, prod


def _sign(table):
    return (-1) ** sum(a > b for a, b in combinations(table, 2))


def _inverse(table):
    """The only possible witness to the inverse tensor, or None."""
    result = [None] * len(table)
    for i, j in enumerate(table):
        if not 0 <= j < len(table) or result[j] is not None:
            return None
        result[j] = i
    return tuple(result)


def test_two_inverse_tensors_on_all_three_slot_tables():
    # Both tensors have the common 1/sqrt(3!) removed. Include binary 11,
    # an illegal value in the zero-based representation.
    tables = tuple(product(range(4), repeat=3))
    for signed in (False, True):
        graph = {}
        for g in permutations(range(3)):
            inverse = _inverse(g)
            graph[g, inverse] = _sign(g) if signed else 1
            assert _sign(g + (3, 4)) == _sign(g)
        assert sum(v * v for v in graph.values()) == factorial(3)
        for a, c in product(tables, repeat=2):
            valid = all(j < 3 and c[j] == i for i, j in enumerate(a))
            assert graph.get((a, c), 0) == valid * (_sign(a) if signed else 1)


def _active_entry(row, column, code, distance):
    """Sum the selector terms directly, including their signs."""
    lines = [int(b[1 - bit] == k[1 - bit])
             for b, k, bit in zip(row, column, code, strict=True)]
    punctured = [int(b == k) - line for b, k, line in zip(row, column, lines)]
    return sum(
        prod(lines[i] if bit else punctured[i] for i, bit in enumerate(mask))
        for mask in product((0, 1), repeat=len(row)) if sum(mask) < distance
    )


def _basis_entry(row, column):
    """Tensor product of the one-factor integral triangular bases."""
    def entry(b, k):
        x, y = b
        if x and y:
            return int(k == b)
        return int(k[0] == x if x else k[1] == y)

    return prod(entry(b, k) for b, k in zip(row, column, strict=True))


def test_sparse_checks_give_unique_extensions_and_disjoint_supports():
    # [4,2,2] with checks z0=z1, z2=z3, information positions 0 and 2.
    row = ((1, 1), (1, 0), (0, 1), (0, 0))
    points = tuple(product(range(2), repeat=2))
    seen = set()
    for data in product((0, 1), repeat=2):
        candidates = [z for z in product((0, 1), repeat=4)
                      if z[::2] == data and z[0] == z[1] and z[2] == z[3]]
        assert len(candidates) == 1
        code, = candidates
        support = set()
        for column in product(points, repeat=4):
            value = _active_entry(row, column, code, 2)
            centers = sum(b == k for b, k in zip(row, column))
            on_lines = all(b[1 - z] == k[1 - z]
                           for b, k, z in zip(row, column, code))
            expected = -comb(3 - centers, 1 - centers) if on_lines and centers < 2 else 0
            assert value == expected
            if value:
                support.add(column)
        assert len(support) == 5
        assert not seen.intersection(support)
        seen.update(support)


def _determinant(matrix):
    """Independent exact elimination in ordinary grid-name order."""
    rows = [list(map(Fraction, row)) for row in matrix]
    result = 1
    for j in range(len(rows)):
        pivot = next(i for i in range(j, len(rows)) if rows[i][j])
        if pivot != j:
            rows[pivot], rows[j] = rows[j], rows[pivot]
            result *= -1
        result *= rows[j][j]
        for i in range(j + 1, len(rows)):
            if rows[i][j]:
                ratio = rows[i][j] / rows[j][j]
                rows[i] = [x - ratio * y for x, y in zip(rows[i], rows[j])]
    return result


def test_all_simultaneous_replacements_in_tensor_square():
    points = tuple(product(range(2), repeat=2))
    grid = tuple(product(points, repeat=2))
    # W has exactly the nine rows with two boundary factors.
    active = [b for b in grid if (1, 1) in b]
    assert len(active) == 7
    fixed = {b: [_basis_entry(b, k) for k in grid] for b in grid if b not in active}
    choices = {(b, x): [_active_entry(b, k, (x, x), 2) for k in grid]
               for b in active for x in range(2)}
    for values in product((0, 1), repeat=len(active)):
        rows = fixed | {b: choices[b, x] for b, x in zip(active, values)}
        assert _determinant([rows[b] for b in grid]) == 1


# One 3-by-3 grid, two active rows, two records per row. Other interior
# points are unit fillers. Physical table index (b,i) is 2*b+i.
_GRID = tuple(product(range(3), repeat=2))
_ACTIVE = (4, 5)
_WORDS = tuple(product((0, 1), repeat=2))


def _first_tables(maps, source):
    """Enumerate all column guesses giving nonzero weights and bijective A."""
    options = []
    for b, row in enumerate(_GRID):
        for i in range(2):
            j = maps[_ACTIVE.index(b)][i] if b in _ACTIVE else i
            choices = []
            for k, column in enumerate(_GRID):
                if b in _ACTIVE:
                    x = source[_ACTIVE.index(b)][i]
                    weight = _active_entry((row,), (column,), (x,), 1)
                elif all(row):
                    weight = int(row == column)
                else:
                    weight = _basis_entry((row,), (column,))
                if weight:
                    choices.append((2 * k + j, weight))
            options.append(choices)

    def extend(table, weight):
        if len(table) == len(options):
            yield table, weight
            return
        for value, entry in options[len(table)]:
            if value not in table:
                yield from extend(table + (value,), weight * entry)

    yield from extend((), 1)


def _transfer_terms(maps, source):
    for table, weight in _first_tables(maps, source):
        inverse = _inverse(table)
        # At (k,j) read (b,i) from C and write (b,j) to H.
        second = tuple(2 * (value // 2) + index % 2
                       for index, value in enumerate(inverse))
        witness = _inverse(second)
        if witness is not None:
            yield witness, weight, _sign(table), _sign(second)


def _accepts(witness, target):
    for b, word in zip(_ACTIVE, target):
        for j, bit in enumerate(word):
            row, col = _GRID[b], _GRID[witness[2 * b + j] // 2]
            if row == col or row[1 - bit] != col[1 - bit]:
                return False
    return True


def test_transfer_on_all_small_maps_and_payloads():
    # Sum over the witnesses rather than using determinant factorization.
    for maps, source in product(product(_WORDS, repeat=2), repeat=2):
        terms = tuple(_transfer_terms(maps, source))
        for target in product(_WORDS, repeat=2):
            actual = sum(weight * sign_h for q, weight, _, sign_h in terms
                         if _accepts(q, target))
            expected = all(
                sorted(f) == [0, 1] and all(x[i] == y[f[i]] for i in range(2))
                for f, x, y in zip(maps, source, target)
            )
            assert actual == int(expected)


def test_sign_must_be_on_second_inverse():
    maps = ((1, 0), (0, 1))
    source = ((1, 1), (1, 1))
    terms = [(weight, sign_a, sign_h)
             for q, weight, sign_a, sign_h in _transfer_terms(maps, source)
             if _accepts(q, source)]
    assert len(terms) == 9
    assert sum(w * h for w, _, h in terms) == 1
    assert sum(w * a for w, a, _ in terms) == -1
    assert sum(w for w, _, _ in terms) == 9
    assert sum(w * a * h for w, a, h in terms) == -9


def test_second_inverse_rejects_balanced_collisions():
    # Each output slice has the right number of records, but both active
    # rows repeat a destination. Some A are bijective while H never is.
    maps = ((0, 0), (1, 1))
    source = ((0, 1), (0, 1))
    assert any(_first_tables(maps, source))
    assert not list(_transfer_terms(maps, source))
