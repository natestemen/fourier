"""Capacity recursion for the two Fourier regions and skew Young actions.

A node is a subroutine, not a cached quantum state. Multiplicities count
every physical invocation, including the inverses. See data/qft_recursive.
"""
from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
from math import isqrt

from .slab_crossover import ranked_caps


def ceil_div(a, b):
    return -(-a//b)


def root10(x):
    """Integer ceiling of the positive tenth root, including exact ties."""
    lo, hi = 0, 1 << ceil_div(x.bit_length(), 10)
    while hi-lo > 1:
        mid = (hi+lo)//2
        if mid**10 < x:
            lo = mid
        else:
            hi = mid
    return hi


def corner_cap(n):
    return (isqrt(8*n+1)+1)//2


@dataclass(frozen=True, order=True)
class Call:
    op: str
    b: int
    area: int = 0
    left: int = 0

    def __post_init__(self):
        if self.b < 1 or self.op not in ("F", "P", "G", "B"):
            raise ValueError("invalid call")
        if (self.op == "F" and self.area) or (self.op != "F" and self.area < 2*self.b):
            raise ValueError("invalid ambient area")
        if not (0 < self.left < self.b if self.op == "B" else self.left == 0):
            raise ValueError("invalid exchange sides")


@dataclass(frozen=True)
class Policy:
    f_split: int
    b_split: int
    f_base: int
    p_base: int
    g_base: int
    b_base: int
    inner_split: int = 0
    plain_factor: int = 0
    adjacent_merges: bool = False

    def __post_init__(self):
        if self.inner_split < 0 or self.inner_split == 1 or self.plain_factor < 0:
            raise ValueError("invalid internal split or ordinary corner multiplier")
        if min(self.f_split, self.b_split) < 2 or min(self.f_base, self.p_base, self.b_base) < 1 or self.g_base < 3:
            raise ValueError("splits >= 2, gather base >= 3 and positive cutoffs required")


@dataclass(frozen=True)
class Merge:
    """Padded counts across all collection, central and uncollection passes."""
    blocks: int
    visits: int
    ribbons: int
    turns: int
    ranks: tuple[int, ...]
    cap: int
    # Per key, number of public H/V ports and boxes per H/V port.
    bands: tuple[tuple[int, int, int, int], ...]
    left: int

    @property
    def slots(self):
        return sum(max(h*x, v*y) for h, v, x, y in self.bands)

    def pairs(self):
        """Record capacity and multiplicity of fixed mixed ribbon gates."""
        a, r = self.left, self.blocks-self.left
        for i, (h, _, x, _) in enumerate(self.bands):
            for j, (_, v, _, y) in enumerate(self.bands[i:], i):
                count = a*r if i == j else self.blocks*(self.blocks-1)
                if h*v*count:
                    yield min(self.cap, x)+min(self.cap, y), h*v*count


@dataclass(frozen=True)
class Exchange:
    width: int
    z: int
    ell: int
    ordinary: Merge
    # Number of real pieces across both sides for each present extreme.
    pieces: tuple[int, ...]
    active: Merge
    adjacent: bool = False

    @property
    def ladder(self):
        """Per merge construction, one rectangle per block pair and direction."""
        m = self.ordinary.blocks
        return m*(m-1)*self.width**2 if self.adjacent else 0

    @property
    def rectangles(self):
        return 2*self.ell*sum(self.pieces)


def _merge(w, a, b, keys, ranks, cap):
    # Within each list, each unordered pair meets twice on strict inversions.
    # Between lists use both strict triangles and the nonexceptional ties.
    strict = ties = horizontal = 0
    for h, v, _, _ in keys:
        strict += horizontal*v
        ties += h*v
        horizontal += h
    count = (a*(a-1)+b*(b-1))*strict + a*b*(2*strict+ties)
    # Sum the number of participating blocks, counting both central sweeps.
    visits = a*(a+1)+b*(b+1)-4+2*(a+b)
    # Both collections skip their first block, on each side and direction.
    return Merge(a+b, visits, count, 3*(a+b)-4, ranks, min(cap, w), tuple(keys), a)


@lru_cache(maxsize=None)
def exchange(call, split, plain_factor=0):
    """General exchange and ordinary active exchanges at the two virtual cuts."""
    n, b = call.area, call.b
    if call.op != "B" or not 2 <= split <= b or b**8 <= n**3:
        raise ValueError("outside the recursive exchange regime")
    w = b//split
    a, r = ceil_div(call.left, w), ceil_div(b-call.left, w)
    z, ell = root10(n**3*b**2), root10(n*b**4)
    low = high = 0
    middle, all_keys = [], []
    for j in range(w.bit_length()):
        h = 1 << j
        v = w//h
        height = min(h, w-h+1)
        key = height, v, v, height
        all_keys.append(key)
        if v >= z:
            low += key[0]
        elif h >= z:
            high += v
        else:
            middle.append(key)
    # Splitting an occupied run of length u adds floor((u-1)/z)
    # pieces. Total additional pieces per extreme per block <= (w-1)//z.
    def pieces(count):
        return min(w, count+(w-1)//z) if count else 0

    keys = [(pieces(low), 0, z, 0), *middle, (0, pieces(high), 0, z)]
    ranks = ranked_caps(w)
    if corner_cap(n) <= plain_factor*z:
        full = _merge(w, a, r, all_keys, ranks, corner_cap(n))
        return Exchange(w, z, ell, full, (), full)
    nr = sum(h > 1 and v > 1 for h, v, _, _ in middle)
    ordinary = _merge(w, a, r, keys, ranks[:nr], z)
    # A short plateau can split into 1+sqrt(2*d_i) plateaus. The paper's
    # three terms total at most (2+sqrt(2))*Z before the addable slot.
    active = _merge(w, a, r, all_keys, ranks, min(corner_cap(n), 4*z+1))
    extremes = tuple((a+r)*pieces(x) for x in (low, high) if x)
    return Exchange(w, z, ell, ordinary, extremes, active)


@dataclass(frozen=True)
class Node:
    call: Call
    children: tuple[tuple[Call, int], ...] = ()
    switches: int = 0
    chunks: int = 0
    exchange: Exchange | None = None

    @property
    def terminal(self):
        return not self.children


def _changes(edges, area, width, count, initial=False):
    edges[Call("F", width)] += count
    # On the initial permutation an extraction acts by a relabeling.
    edges[Call("P", width, area)] += count//2 if initial else count


def direct_switches(call):
    b = call.b
    if call.op == "P":
        return b*(b-1)//2
    if call.op == "G":
        return ((b+1)//2)*(b//2)//2 if b % 2 else (b//2)*(b//2-1)//2
    if call.op == "B":
        return call.left*(b-call.left)
    raise ValueError("a Fourier leaf has its own induction schedule")


@lru_cache(maxsize=32768)
def expand(call, policy):
    op, b, n = call.op, call.b, call.area
    edges = Counter()
    switches = chunks = 0
    ex = None
    if op == "F":
        if b <= policy.f_base or b < policy.f_split:
            return Node(call)
        chunks = policy.f_split
        w = ceil_div(b, chunks)
        # A balanced odd bisection uses one extra box in the padded P area.
        _changes(edges, max(2*b, b+2*w), w, 8*chunks, initial=True)
        for v in ranked_caps(w):
            _changes(edges, 2*b, v, 4*chunks)
        edges[Call("P", b, 2*b)] += 2
    elif op == "P" and b > policy.p_base:
        switches = 2*(b//2)
        edges[Call("G", b, n)] += 2
        for v in ((b+1)//2, b//2):
            edges[Call("P", v, n)] += 1
    elif op == "G" and b > policy.g_base:
        a = 2*((b+1)//4)
        for v in (a, b-a):
            edges[Call("G", v, n)] += 1
        edges[Call("B", (b+1)//2, n, a//2)] += 1
    elif op == "B" and b > policy.b_base and b >= policy.b_split and b**8 > n**3:
        ex = exchange(call, policy.b_split, policy.plain_factor)
        if policy.adjacent_merges:
            ex = replace(ex, adjacent=True)
            switches = ex.ladder*(1+len(ex.pieces))
        # Active words use the ordinary construction once. They do not
        # re-enter the general same-width exchange.
        for merge, copies in ((ex.ordinary, 1), (ex.active, len(ex.pieces))):
            if copies:
                _changes(edges, n, ex.width, copies*4*merge.blocks)
                for v in merge.ranks:
                    _changes(edges, n, v, copies*2*merge.turns)
    else:
        return Node(call, switches=direct_switches(call))
    return Node(call, tuple(sorted(edges.items())), switches, chunks, ex)


def tree(n, policy):
    """Topologically ordered calls and multiplicities, without unfolding the tree."""
    root = Call("F", n)
    postorder = {}
    inner = replace(policy, f_split=policy.inner_split or policy.f_split)

    def visit(call):
        if call not in postorder:
            node = expand(call, policy if call == root else inner)
            for child, count in node.children:
                assert count > 0
                assert (child.b, "BGPF".index(child.op)) < (call.b, "BGPF".index(call.op))
                visit(child)
            postorder[call] = node

    visit(root)
    counts = Counter({root: 1})
    for call in reversed(postorder):
        node = postorder[call]
        for child, count in node.children:
            counts[child] += count*counts[call]
        yield node, counts[call]


def _contract_minima(jump, rank):
    """Minimum rank on each directed cycle, by shrinking the vertex bank.

    See docs/qft/compiler/three-logs.md for the reversible schedule. The
    Python evaluator uses ordinary indexing for the batched joins.
    """
    n = len(jump)
    moving = [i for i in range(n) if i != jump[i]]
    if not moving:
        return list(rank)
    groups = [[] for _ in range(2 * n.bit_length())]
    for i in moving:
        # Coordinate of a differing bit and its value here: adjacent
        # vertices cannot have the same pair.
        bit = (i ^ jump[i]).bit_length() - 1
        groups[2 * bit + ((i >> bit) & 1)].append(i)
    pred = [0] * n
    for i, j in enumerate(jump):
        pred[j] = i
    remove = [False] * n
    for group in groups:
        for i in group:
            remove[i] = not (remove[pred[i]] or remove[jump[i]])

    keep = [i for i in moving if not remove[i]]
    assert 0 < len(keep) <= 2 * n // 3
    index = {i: k for k, i in enumerate(keep)}
    links, values = [], []
    for i in keep:
        j = jump[i]
        links.append(index[jump[j] if remove[j] else j])
        values.append(min(rank[i], rank[j]) if remove[j] else rank[i])
    result = list(rank)
    for i, value in zip(keep, _contract_minima(links, values), strict=True):
        result[i] = value
        if remove[jump[i]]:
            result[jump[i]] = value
    return result


def benes(permutation, *, compact=False):
    """Executable edge-color control algorithm, old slot -> new slot, zero-based."""
    n = len(permutation)
    if n < 2 or sorted(permutation) != list(range(n)):
        raise ValueError("need a permutation of at least two letters")
    g = tuple(permutation) + ((n,) if n % 2 else ())
    inv = [0]*len(g)
    for i, j in enumerate(g):
        inv[j] = i
    jump = [inv[j ^ 1] ^ 1 for j in g]
    rank = [i+1 if i < n else 0 for i in range(len(g))]
    if compact:
        rank = _contract_minima(jump, rank)
    else:
        for _ in range(n.bit_length()):
            rank = [min(v, rank[j]) for v, j in zip(rank, jump)]
            jump = [jump[j] for j in jump]
    upper = [v > rank[i ^ 1] for i, v in enumerate(rank)]
    before = tuple(not upper[i] for i in range(0, n-1, 2))
    after = tuple(not upper[inv[i]] for i in range(0, n-1, 2))
    children = tuple(tuple(g[i]//2 for i in range(n) if upper[i] == color)
                     for color in (True, False))
    return before, children, after


def gather_word(b, offset=0):
    """Adjacent witness for the gather bisection. Exchanges here are ideal block swaps."""
    if b <= 3:
        if b == 3:
            yield offset+1
        return
    a = 2*((b+1)//4)
    yield from gather_word(a, offset)
    yield from gather_word(b-a, offset+a)
    # Move each E2 through all of O1.
    for j in range((b-a+1)//2):
        yield from range(offset+a+j-1, offset+a//2+j-1, -1)


def action_word(permutation, offset=0):
    """An exact small-instance witness using the same splits as the price model."""
    if len(permutation) < 2:
        return
    before, (upper, lower), after = benes(permutation)
    for i, bit in enumerate(before):
        if bit:
            yield offset+2*i
    gather = tuple(gather_word(len(permutation), offset))
    yield from gather
    yield from action_word(upper, offset)
    yield from action_word(lower, offset+len(upper))
    yield from reversed(gather)
    for i, bit in enumerate(after):
        if bit:
            yield offset+2*i


def merge_word(merge):
    """Small-instance adjacent band crossings, including single-key exceptional ties.

    Start with block-major (block, key) tokens, indexing A then B. Each
    item is a slot and its two tokens before the swap. A tie between
    fixed bands stands for one group exchange across the entire key.
    """
    a, r = merge.left, merge.blocks-merge.left
    width = len(merge.bands)
    order = [(i, j) for i in range(merge.blocks) for j in range(width)]

    def reorder(start, stop, key):
        # Stable insertion by the requested key, using adjacent swaps.
        for i in range(start+1, stop):
            while i > start and key(order[i-1]) > key(order[i]):
                yield i-1, order[i-1], order[i]
                order[i-1], order[i] = order[i], order[i-1]
                i -= 1

    # Append A in order. Prepend B from the far end (mirror both comparisons).
    yield from reorder(0, a*width, lambda t: t[1])
    for j in range(len(order)-2, a*width-1, -1):
        while j+1 < len(order) and order[j][1] > order[j+1][1]:
            yield j, order[j], order[j+1]
            order[j], order[j+1] = order[j+1], order[j]
            j += 1
    yield from reorder(0, len(order), lambda t: t[1])
    # Adjacent exceptional groups cross before ordinary equal keys.
    for k, (h, v, _, _) in enumerate(merge.bands):
        if not h*v:
            start = k*merge.blocks
            yield from reorder(start, start+merge.blocks, lambda t: t[0] < a)
    yield from reorder(0, len(order), lambda t: t[0] < a)
    # Restore B and A in original block order by reversing the two sorts.
    # For each block, take keys from last to first in an inverse append,
    # or first to last in an inverse prepend.
    for block in reversed(range(a+1, a+r)):
        for k in reversed(range(width)):
            i = order.index((block, k))
            end = (block-a)*width+k
            while i < end:
                yield i, order[i], order[i+1]
                order[i], order[i+1] = order[i+1], order[i]
                i += 1
    for block in range(a-1):
        for k in range(width):
            i = order.index((block, k))
            start = (r+block)*width+k
            while i > start:
                yield i-1, order[i-1], order[i]
                order[i-1], order[i] = order[i], order[i-1]
                i -= 1


def virtual_cut(lengths, hits, left):
    """Active piece lengths, negative-row sign and outgoing incidence rows."""
    if not 0 < left < len(lengths) or any(x < 0 for x in lengths):
        raise ValueError("invalid real pieces")
    if any(len(row) != len(lengths) or any(x not in (0, 1) for x in row) for row in hits):
        raise ValueError("invalid incidence matrix")
    active = tuple(v-sum(row[j] for row in hits) for j, v in enumerate(lengths))
    if min(active) < 0:
        raise ValueError("too many hits")
    inversions = sum(sum(row[:left])*sum(row[left:]) for row in hits)
    return active, (-1)**inversions, tuple(row[left:]+row[:left] for row in hits)


def merge_ladder(a, b, exceptional=()):
    """Adjacent Young slots for two sorted lists. Separate the exceptional ties.

    A and B are the per-letter keys, including duplicates. Between the
    two layers the exceptional groups must be exchanged separately.
    """
    if sorted(a) != list(a) or sorted(b) != list(b):
        raise ValueError("need sorted keys")
    for first in (True, False):
        yield tuple(i+j for j, y in enumerate(b) for i, x in reversed(list(enumerate(a)))
                    if ((x > y) if first else (x < y or (x == y and x not in exceptional))))
