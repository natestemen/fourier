"""Capacity recursion for the two Fourier regions and skew Young actions.

A node is a subroutine, not a cached quantum state. Multiplicities count
every physical invocation, including the inverses. See data/qft_recursive.
"""
from collections import Counter
from dataclasses import dataclass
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

    def __post_init__(self):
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


@dataclass(frozen=True)
class Exchange:
    width: int
    z: int
    ell: int
    ordinary: Merge
    # Number of real pieces across both sides for each present extreme.
    pieces: tuple[int, ...]
    active: Merge

    @property
    def rectangles(self):
        return 2*self.ell*sum(self.pieces)


def _merge(w, a, b, keys, ranks, cap):
    # Within each list, each unordered pair meets twice on strict inversions.
    # Between lists use both strict triangles and the nonexceptional ties.
    strict = ties = horizontal = 0
    for h, v in keys:
        strict += horizontal*v
        ties += h*v
        horizontal += h
    count = (a*(a-1)+b*(b-1))*strict + a*b*(2*strict+ties)
    # Sum the number of participating blocks, counting both central sweeps.
    visits = a*(a+1)+b*(b+1)-4+2*(a+b)
    # Both collections skip their first block, on each side and direction.
    return Merge(a+b, visits, count, 3*(a+b)-4, ranks, min(cap, w))


@lru_cache(maxsize=None)
def exchange(call, split):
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
        key = min(h, w-h+1), v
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

    keys = [(pieces(low), 0), *middle, (0, pieces(high))]
    ranks = ranked_caps(w)
    nr = sum(h > 1 and v > 1 for h, v in middle)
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


def f_chunks(b, split):
    # Use balanced blocks and keep the largest block <= floor(b/2).
    return max(split, ceil_div(b, b//2))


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
        chunks = f_chunks(b, policy.f_split)
        w = ceil_div(b, chunks)
        _changes(edges, 2*b, w, 8*chunks, initial=True)
        for v in ranked_caps(w):
            _changes(edges, 2*b, v, 4*chunks)
        edges[Call("P", b, 2*b)] += 2
    elif op == "P" and b > policy.p_base:
        switches = 2*(b//2)
        edges[Call("G", b, n)] += 2
        for v in ((b+1)//2, b//2):
            edges[Call("P", v, n)] += 1
    elif op == "G" and b > policy.g_base:
        a = 2*(b//4)
        for v in (a, b-a):
            edges[Call("G", v, n)] += 1
        edges[Call("B", (b+1)//2, n, a//2)] += 1
    elif op == "B" and b > policy.b_base and b >= policy.b_split and b**8 > n**3:
        ex = exchange(call, policy.b_split)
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

    def visit(call):
        if call not in postorder:
            node = expand(call, policy)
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


def benes(permutation):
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
    a = 2*(b//4)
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
