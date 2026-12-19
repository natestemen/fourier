"""Logical CNOT and Toffoli allowances outside the direct QFT rotations.

See docs/qft/compiler/direct-overhead.md for the schedule and conventions.
The subtotals exclude angle evaluation, lookup, kickback and gradient.
"""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

from .direct_clifford_cost import _blocks, _ceil_root, _pow2
from .reversible_join_probe import bitonic_comparators


@dataclass(frozen=True)
class Pair:
    cx: int = 0
    ccx: int = 0

    def __add__(self, other):
        return Pair(self.cx + other.cx, self.ccx + other.ccx)

    def __mul__(self, repeats):
        return Pair(repeats * self.cx, repeats * self.ccx)

    __rmul__ = __mul__


@dataclass(frozen=True)
class Overhead:
    generators: Pair
    branching: Pair
    weights: Pair
    tags: Pair
    reflections: Pair
    sorts: Pair
    bookkeeping: Pair

    @property
    def counted(self):
        return (self.generators + self.branching + self.weights + self.tags
                + self.reflections + self.sorts)

    @property
    def total(self):
        return self.counted + self.bookkeeping

    @property
    def cx(self):
        return self.total.cx

    @property
    def ccx(self):
        return self.total.ccx


# Forward prices for normalized_masses. In particular _multiply consumes
# partial rows as scratch, with no wide addition for the first row.
def _add(w):
    return Pair(8*w, w)


def _sub(w):
    return Pair(9*w, w)


def _mux(w):
    return Pair(3*w, w)


def _multiply(p, s):
    return Pair(5*p*(s-1), p*s + p*(s-1))


def _compare(w):
    # Cuccaro MAJ, copy carry, reverse MAJ.
    return Pair(4*w + 1, 2*w)


def _public_eq(w):
    # Invert the bits that must be zero, AND, restore the input bits.
    return Pair(0, w-1)


def _factor(s, b):
    """One forward bounded-factor update. Includes denominator guard."""
    gaps = 2*_sub(s)
    guard = Pair(2*(s-1), s-1 + 3)
    choose = 2*_mux(s)
    product = _multiply(b+1, s)
    divide = (b+1+s) * (_sub(s+2) + _mux(s+2))
    return gaps + guard + choose + product + divide


@lru_cache(maxsize=128)
def _generator(s, axial):
    # Three passes, on the original, canonical and final pair.
    tag = _public_eq(s) + _compare(s) + Pair(ccx=1)
    gap = 2*_add(s) + _sub(s)
    nonsingleton = 3*_public_eq(s) + Pair(ccx=2)
    test = tag + gap + nonsingleton + Pair(ccx=2)
    swaps = 4*s*Pair(2, 1)
    # Two XORs of the negative test into f and one CZ via H-CX-H.
    base = 6*test + swaps + Pair(cx=3)
    square = Pair(cx=s) + _multiply(s, s)
    return base if axial else base + 2*square


def _branch_scans(s, k):
    """Exact start_branch + finish_branch for k padded slots."""
    t = k.bit_length()-1
    # Equality against public i costs t + popcount(i) CX each way.
    ones = k*t//2
    enable = Pair(2*s+1, 2*(s-1))
    attach = 2*Pair(k*t + ones, k*(t+1)) + Pair(ccx=3*s*k)
    erase = 2*k*Pair(3*s, s+1) + Pair(cx=ones)
    disable = Pair(6*s+1, 2*(s-1))
    return enable + attach + erase + disable


@lru_cache(maxsize=512)
def _per_capacity(s, k):
    """Non-rotation branching per column and two reflections per iterate."""
    t = k.bit_length()-1
    branch = _branch_scans(s, k) + 2*(k-1)*_public_eq(t)
    source = _public_eq(3*s+t+1) + _public_eq(s) + _compare(s) + Pair(ccx=2)
    target = _public_eq(s+1)
    return branch, 2*(source + target)


def _greater(c, a, b, carry, decision):
    """Toggle decision on a > b using the carry out of a + ~b."""
    start = len(c.gates)
    for x, y in zip(a, b, strict=True):
        c.x(y)
        c.cx(x, y)
        c.cx(x, carry)
        c.ccx(y, carry, x)
        carry = x
    end = len(c.gates)
    c.cx(carry, decision)
    c.append(g.inverse() for g in reversed(c.gates[start:end]))


def emit_sort(c, records, key, *, decisions=None):
    """Sort full wire records in place by unsigned little-endian key.

    Return one decision wire per comparator. Pass those decisions back
    after use with the original sorted data to reverse and release them.
    """
    network = bitonic_comparators(len(records))
    reverse = decisions is not None
    if reverse:
        if len(decisions) != len(network):
            raise ValueError("wrong number of sort decisions")
    else:
        decisions = c.allocate(len(network))
    carry, = c.allocate(1)
    order = range(len(network))
    for i in reversed(order) if reverse else order:
        j, k, ascending = network[i]
        a, b = (records[j], records[k]) if ascending else (records[k], records[j])
        if not reverse:
            _greater(c, key(a), key(b), carry, decisions[i])
        pairs = zip(a, b, strict=True)
        for x, y in reversed(tuple(pairs)) if reverse else pairs:
            c.cx(x, y)
            c.ccx(decisions[i], y, x)
            c.cx(x, y)
        if reverse:
            _greater(c, key(a), key(b), carry, decisions[i])
    c.release((carry,))
    if reverse:
        c.release(decisions)
    else:
        return decisions


@lru_cache(maxsize=512)
def _sort(s, records, key):
    """Bitonic sort retaining its decisions, followed by literal reversal."""
    h = records.bit_length()-1
    comparators = records*h*(h+1)//4
    return 2*comparators * (_compare(key) + (3*s+1)*Pair(2, 1))


@lru_cache(maxsize=512)
def _corners(s, records):
    # Two lists. Prepare and clear a copy of each computed word, so the
    # sort retains no adder or subtractor history. Rows are public.
    content = 2*_sub(s) + Pair(cx=s)
    columns = 2*_add(s) + Pair(cx=2*s)
    prep = 2*(_compare(s) + content) + columns
    return 2*records*prep


@lru_cache(maxsize=512)
def _final(s, records):
    # Per row, uncompute equality and increment immediately after writing
    # the new rank. Both sorts and the scan reverse after the column XOR.
    same = Pair(cx=2*s) + _public_eq(s)
    rank = 2*(same + _add(s)) + _mux(s)
    return 2*records*(2*rank + Pair(cx=3*s))


@lru_cache(maxsize=32)
def _structure(n):
    """Accumulate equal-width subproblems before applying gate prices."""
    calls = factors = nodes = tag_nodes = 0
    columns_by_k, rounds_by_k, levels_by_size = Counter(), Counter(), Counter()
    for first, last, r, k, d, records in _blocks(n):
        levels = last-first+1
        columns = levels*(2*r+1)
        calls += columns*(first+last-2)//2
        factors += levels*k*(k-1)
        nodes += levels*(k-1)
        tag_nodes += columns*(d-1)
        columns_by_k[k] += columns
        rounds_by_k[k] += levels*r
        levels_by_size[records] += levels
    return (calls, factors, nodes, tag_nodes, columns_by_k, rounds_by_k, levels_by_size)


def stream_extra(n, weight_bits):
    """Extra leaf work for compute, copy, reverse, then repeat on cleanup."""
    if any(type(v) is not int or v < 1 for v in (n, weight_bits)):
        raise ValueError("degree and precision must be positive integers")
    _, factors, nodes, *_ = _structure(n)
    leaves = nodes + n-1
    return (2*factors*_factor(n.bit_length()+2, weight_bits)
            + Pair(cx=2*leaves*(weight_bits+1)))


def overhead(n, angle_bits, weight_bits, *, axial=False):
    """Bound the fixed-degree, one-line input, cached-column schedule.

    The public angle bits only affect X and rotation charges. Set axial
    when the generator uses a distance lookup instead of a squared input.
    """
    if any(type(v) is not int or v < 1 for v in (n, angle_bits, weight_bits)):
        raise ValueError("degree and precisions must be positive integers")
    if n == 1:
        return Overhead(*(Pair() for _ in range(7)))
    s, b = n.bit_length()+2, weight_bits
    u = b + 1 + _ceil_root(2*n).bit_length()
    calls, factors, nodes, tag_nodes, columns_by_k, rounds_by_k, levels_by_size = _structure(n)

    branching = reflections = Pair()
    for k, columns in columns_by_k.items():
        branch, reflect = _per_capacity(s, k)
        branching += columns*branch
        reflections += rounds_by_k[k]*reflect
    weights = 2*factors*_factor(s, b) + nodes*(2*_add(u) + Pair(cx=4*u))
    tags = 2*tag_nodes*_public_eq(s-1)

    # One-line deletion and inverse reconstruction, swap included.
    convert = 2*(2*_compare(s) + _sub(s) + _add(s)) + Pair(cx=5*s)
    # Each endpoint scans m shape words. Add the equality bit in place
    # with _add_mod and conditionally copy the new column.
    update = 2*_public_eq(s) + Pair(4*s, 3*s)
    final = _pow2(2*n)
    sorts = 2*(_sort(s, final, 2*s+1) + _sort(s, final, s+1))
    bookkeeping = (n*(n-1)//2)*convert + _final(s, final)
    bookkeeping += (n-1)*Pair(cx=3*s) + (n*(n+1)//2 - 1)*update
    for records, levels in levels_by_size.items():
        sorts += 2*levels*_sort(s, records, s+1)
        bookkeeping += levels*_corners(s, records)
    return Overhead(calls*_generator(s, axial), branching, weights, tags,
                    reflections, sorts, bookkeeping)
