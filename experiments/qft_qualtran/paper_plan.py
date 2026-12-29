"""Integer call DAG for hexagon/recursion.tex and bounds.tex.

The proof uses one M at every depth. All widths below M are bases.
Counts on edges include the inverse uses. No sharing of quantum outputs.
"""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

from ..qft_recursive_plan import Call, ceil_div, corner_cap, direct_switches, root10

PROOF_M = 1 << 70
EPS_BITS = 10  # ceil(log2(1/0.001))


@dataclass(frozen=True)
class Merge:
    width: int
    blocks: int
    visits: int
    ribbons: int
    cap: int


@dataclass(frozen=True)
class Exchange:
    z: int
    ell: int
    primary: Merge
    active: Merge
    pieces: tuple
    middle: int

    @property
    def rectangles(self):
        return 2*self.ell*sum(self.pieces)


def exchange(call, m):
    """Padded merge capacities. Group extreme bands before counting ties."""
    n, b, w = call.area, call.b, call.b//m
    a, r = ceil_div(call.left, w), ceil_div(b-call.left, w)
    z, ell = root10(n**3*b**2), root10(n*b**4)
    low = high = middle = rows = cols = 0
    for j in range(w.bit_length()):
        h, v = 1 << j, w >> j
        if v >= z:
            low += h
        elif h >= z:
            high += v
        else:
            middle += 1
            rows += h
            cols += v
    # Splitting runs of total length <= w introduces at most (w-1)//z pieces.
    def pieces(count):
        return min(w, count+(w-1)//z) if count else 0

    lo, hi = pieces(low), pieces(high)
    blocks = a+r
    visits = a*(a+1)+r*(r+1)-4+2*blocks
    # Within each list each block pair meets twice. Both triangles
    # across the lists also fit this count. Reserve the band lemma per
    # meeting, never the separate worst case for each band pair.
    meetings = blocks*(blocks-1)
    extra = lo*(cols+hi)+rows*hi
    primary = Merge(w, blocks, visits, meetings*(6*w+extra), min(z, w))
    active = Merge(w, blocks, visits, meetings*6*w, min(corner_cap(n), 4*z+1, w))
    return Exchange(z, ell, primary, active, tuple(blocks*p for p in (lo, hi) if p), middle)


@lru_cache(maxsize=32768)
def expand(call, m):
    """Return children with multiplicities, local switches, block count and exchange."""
    if m < 2 or (m < 4 and call.op != "F"):
        raise ValueError("Fourier-only splits require M >= 2, other calls require M >= 4")
    op, b, n = call.op, call.b, call.area
    children = Counter()
    switches = blocks = 0
    ex = None

    def change(v, count, area=n, initial=False):
        children[Call("F", v)] += count
        # The initial action on the permutation is just a relabeling.
        children[Call("P", v, area)] += count//2 if initial else count

    if b < m or (op == "B" and b**8 <= n**3):
        switches = 0 if op == "F" else direct_switches(call)
    elif op == "F":
        w = b//m
        blocks = ceil_div(b, w)
        change(w, 8*blocks, 2*b, initial=True)
        for i in range(1, w.bit_length()+1):
            change(w//i, 4*blocks, 2*b)
        children[Call("P", b, 2*b)] += 2
    elif op == "P":
        switches = 2*(b//2)
        children[Call("G", b, n)] += 2
        for v in (b//2, (b+1)//2):
            children[Call("P", v, n)] += 1
    elif op == "G":
        a = 2*(b//4)
        for v in (a, b-a):
            children[Call("G", v, n)] += 1
        children[Call("B", (b+1)//2, n, a//2)] += 1
    else:
        ex = exchange(call, m)
        w, blocks = ex.primary.width, ex.primary.blocks
        # The virtual cuts use the original side capacities. Each has
        # one ordinary exchange, with no further extreme tie at that cut.
        copies = len(ex.pieces)
        change(w, 4*blocks*(1+copies))
        for i in range(1, w.bit_length()+1):
            turns = (3*blocks-4)*(int(i <= ex.middle)+copies)
            if turns:
                change(w//i, 2*turns)
    return tuple(children.items()), switches, blocks, ex


def plan(n, m=PROOF_M):
    """Topological order, invocation counts, and maximum Fourier depth."""
    if m < 4:
        raise ValueError("the gather bisection requires M >= 4")
    root = Call("F", n)
    seen, order = set(), []

    def visit(call):
        if call in seen:
            return
        seen.add(call)
        for child, _ in expand(call, m)[0]:
            visit(child)
        order.append(call)

    visit(root)
    counts = Counter({root: 1})
    depth = {root: 1}
    for call in reversed(order):
        for child, copies in expand(call, m)[0]:
            counts[child] += counts[call]*copies
            depth[child] = max(depth.get(child, 0), depth[call]+int(child.op == "F"))
    return order, counts, max(depth.values())


def call_bits(n, calls, m):
    """Exponent before ceil(log2 R) in the paper's per-slot rule."""
    exponent = EPS_BITS+15+((n**3-1).bit_length()+1)//2
    if m == PROOF_M:
        if calls**2 > 16000**2*n**3:
            raise ArithmeticError("paper call bound exceeded")
        return exponent
    # For experimental M, preserve the error reserve even without contraction.
    return max(exponent, EPS_BITS+1+(calls-1).bit_length())
