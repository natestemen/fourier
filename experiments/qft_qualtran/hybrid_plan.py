"""Attach finite base cutoffs and packed implementation widths to the paper DAG."""
from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache

from .. import qft_recursive_plan as finite
from ..qft_recursive_plan import Call, Node, ceil_div
from . import paper_plan


@dataclass(frozen=True)
class Layout:
    """Keep a fixed split everywhere, or choose finite cutoffs for a given root.

    inner=0 stops after one Fourier grid. A positive inner opens another
    grid at the largest rank. exchange is the targeted B block width.
    """
    n: int
    m: int
    inner: int = 0
    exchange: int = 0
    tight: bool = False
    repeat: bool = False
    adjacent: bool = False

    def __post_init__(self):
        if self.n < 4 or self.exchange < 0:
            raise ValueError("need n >= 4 and a nonnegative exchange target")
        if self.repeat:
            if self.m < 4 or self.inner or self.exchange or self.tight or self.adjacent:
                raise ValueError("the uniform policy has just one split")
        elif not 2 <= self.m <= self.n or not 0 <= self.inner <= self.width or self.inner == 1:
            raise ValueError("invalid split")
        if self.adjacent and not self.exchange:
            raise ValueError("adjacent merges require an exchange")

    @property
    def width(self):
        return ceil_div(self.n, self.m)

    @property
    def capacity(self):
        return self.n if self.repeat else self.m*self.width

    @property
    def root(self):
        return Call("F", self.capacity)

    def node(self, call):
        b, op = call.b, call.op
        m = self.m
        if not self.repeat:
            if op == "F":
                if call != self.root:
                    if not self.inner or b < self.width:
                        return Node(call)
                    m = self.inner
                    # Shorter sizes are a promise of F. Invoke the paper
                    # schedule on the least multiple of the split fitting b.
                    b = ceil_div(b, m)*m
                if self.tight:
                    # The packed orientation bounds omit trivial changes.
                    policy = finite.Policy(m, 2, 1, b, max(b, 3), b)
                    node = finite.expand(Call("F", b), policy)
                    return replace(node, call=call)
            elif op == "B" and self.exchange:
                m = max(4, b//self.exchange)
            else:
                # Open the two top-level permutation actions and gathers
                # once in the full comparison. Other actions use direct words.
                m = self.capacity if self.exchange else self.capacity+1
        scheduled = Call("F", b) if op == "F" else call
        children, switches, blocks, ex = paper_plan.expand(scheduled, m)
        merge = None
        if ex:
            # Same paper children, with per-port widths for the local kernels.
            merge = finite.exchange(call, m)
            assert ex.pieces == merge.pieces and ex.primary.width == merge.width
            assert blocks == merge.ordinary.blocks and ex.rectangles == merge.rectangles
            if self.adjacent:
                merge = replace(merge, adjacent=True)
                switches = (1+len(ex.pieces))*merge.ladder
        return Node(call, children, switches, blocks, merge)


@lru_cache(maxsize=512)
def tree(layout):
    """Postorder rows with physical multiplicities and Fourier depth."""
    seen = {}

    def visit(c):
        if c in seen:
            return
        node = layout.node(c)
        for child, count in node.children:
            assert count > 0
            if c.op == "F" and child.op == "P":
                assert child.b <= grid_width(node)
            else:
                assert (child.b, "BGPF".index(child.op)) < (c.b, "BGPF".index(c.op))
            visit(child)
        seen[c] = node

    visit(layout.root)
    counts = Counter({layout.root: 1})
    depth = {layout.root: 1}
    for node in reversed(seen.values()):
        for child, count in node.children:
            counts[child] += counts[node.call]*count
            depth[child] = max(depth.get(child, 0), depth[node.call]+int(child.op == "F"))
    return tuple((node, counts[node.call], depth[node.call]) for node in seen.values())


def grid_width(node):
    """Use a full last block for a packed clock only when its width requires it."""
    w = max(c.b for c, _ in node.children if c.op == "F")
    b = max(c.b for c, _ in node.children if c.op == "P")
    return b if ceil_div(b, node.chunks) == w else w*node.chunks
