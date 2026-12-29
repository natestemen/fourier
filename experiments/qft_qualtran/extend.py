"""Extend the two plotted curves with exact class sums on the same schedules.

Keep the million-box split and cutoff rules. No fitted growth law, gate
synthesis, or full Clifford vector is needed for the Toffoli-class metric.
"""
import argparse
from functools import cached_property, lru_cache
from importlib.metadata import version
from pathlib import Path

import numpy as np
from attrs import frozen

from .. import qft_grid as packed
from ..qft_recursive_cost import ROOT, allocate, parts, slots
from ..qft_recursive_grid import boundary, transfers
from ..qft_recursive_plan import Policy, tree
from ..shared_lookup_cost import _merge_size
from .benchmark import DATA, save, upstream
from .frontier import Difference
from .grid import Frontier, OuterGrid, Tick, gates, toffoli_class
from .large_tables import signed_grid, star_cost
from .logs import StarLogs

SIZES = (125_000, 150_000, 175_000, 200_000, 300_000, 400_000, 500_000, 750_000,
         1_500_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000, 10_000_000,
         20_000_000, 30_000_000, 40_000_000, 45_000_000, 50_000_000,
         75_000_000, 100_000_000)
SENSITIVITY = (1_000_000, 2_000_000, 5_000_000, 10_000_000, 20_000_000,
               50_000_000, 100_000_000)


def options(n, m, k):
    """Evaluate packed_pulses.limits for every q and B in batches.

    In a band starting at r, each q has 1+floor((height-1)/q) cases.
    Their rewards are independent of the rewind capacity B. Reduce by q
    only after adding the B-dependent rewind terms and dividing by height.
    """
    w = (n+m-1)//m
    # Each band contributes at most w firsts, w extras and w rewinds per chunk.
    if 3*n*m*w*w.bit_length() >= 1 << 63:
        raise OverflowError("use larger integer clock batches")
    qs = np.arange(1, k+1, dtype=np.int64)
    moves = np.arange(1, 17, dtype=np.int64)
    ticks = np.zeros((16, k), dtype=np.int64)
    for second in (False, True):
        best = np.zeros_like(ticks)
        rewinds = np.zeros_like(moves)
        prefix = []
        first = 0
        for j in range(w.bit_length()):
            r = 1 << j
            z = min(w, (2*r if second else r)-1)
            first += z
            rewinds += max(0, m*z-1)//moves
            repeats = 1+(min(r, k, w-r+1)-1)//qs
            start = np.cumsum(repeats)-repeats
            q = np.repeat(qs, repeats)
            f = np.arange(len(q), dtype=np.int64)-np.repeat(start, repeats)
            extra = np.where(q >= j+1, np.minimum((w-z+q-1)//q, w//q), w//q)
            width, height = z, f
            reward = np.full_like(q, first)
            for earlier, cap in reversed(prefix):
                count = (cap-1)//q
                covered = earlier*count+width*height-earlier*np.minimum(height, count)
                reward += np.minimum(extra, covered)
                width, height = earlier, np.minimum(height, count)
            reward += np.minimum(extra, width*height)
            base, divisor = m*reward, r+f*q
            for i, back in enumerate(rewinds):
                values = n*(base+back)//divisor
                best[i] = np.maximum(best[i], np.maximum.reduceat(values, start))
            prefix.append((z, min(r, k)))
        ticks += best
    for q in range(1, k+1):
        for move in range(1, 17):
            yield move, q, int(ticks[move-1, q-1])


def difference_products(gate):
    """Count the ANDs in the merge, duplicate tests and rank switches."""
    k, d = gate.k, gate.d
    half = 1 << ((4 if gate.vertex else 2)*k-1).bit_length()
    size = 2*half
    levels = size.bit_length()-1
    inputs = (2 if gate.vertex else 4)*k*d
    merge = 2*d*_merge_size(half, half)
    survivors = (2*size-1)*(d-1)+2*(size-1)
    ranks = size*(levels+1)
    switches = half*sum(3+d+levels-bit for bit in range(levels))
    return inputs+merge+survivors+ranks+switches+4*k*d


@lru_cache(maxsize=1024)
def class_count(gate):
    """Traverse the existing call graph, replacing two large Boolean tapes."""
    if isinstance(gate, StarLogs):
        return star_cost(gate.n, gate.k, (2*gate.n).bit_length(), gate.b)[0]
    if isinstance(gate, Difference):
        return difference_products(gate)
    if isinstance(gate, (OuterGrid, Tick, Frontier)):
        return sum(count*class_count(child) for child, count in gate.operations())
    gc = gates(gate)
    # Summing t//4 within a component is exact in the absence of remainders.
    assert gc.t % 4 == 0
    return toffoli_class(gc)


@frozen
class LargeGrid(OuterGrid):
    """Supply only the legacy quantities needed by the packed schedule."""

    @cached_property
    def grid_info(self):
        n, m, s = self.n, self.chunks, self.n.bit_length()+2
        g, c = self.layout
        k, d, b = c.mode_cap, c.bits, c.angle_bits
        _, legacy = star_cost(n, k, d, b)
        _, q, moves, ticks, _, _, geo = packed._layout(
            n, m, packed.tabs.Cost(ands=legacy), True, None, 4*self.tol, options=options(n, m, k))
        return dict(block=q, moves=moves, ticks=ticks, geometry_ct=geo,
                    toggle_ct=boundary(n, c)[1],
                    launches_ct=c.uniform*(packed.sw.kickback_cost(b).total+500*s+4*(b+1)),
                    transfer=transfers(n, m, s), placements=packed.boundaries(g, c)[1],
                    signed=signed_grid(g, c))

    def total(self):
        return class_count(self)+sum(self.allowances().values())


def counts(n, chunks=10):
    """Full recursion with adjacent merges, using the fixed large-input policy."""
    h = n//2
    policy = Policy(chunks, h//4, (n-1)//chunks, h, h+1, 1, 2, 2, True)
    nodes = tuple(tree(n, policy))
    unit = allocate(nodes)
    root = LargeGrid(n, chunks, ROOT)
    rest = induction = inner = calls = 0
    graph = class_count(root)
    for i, (node, count) in enumerate(nodes):
        if i and node.call.op == "F" and not node.terminal:
            child = LargeGrid(node.call.b, node.chunks, slots(node)*unit)
            inner += count*child.total()
            graph += count*class_count(child)
            calls += count
        for name, charge in parts(node, unit, False, root=i == 0, include_grid=False):
            rest += count*charge.gates
            if name == "induction":
                induction += count*charge.gates
    info = root.grid_info
    return dict(n=n, chunks=chunks, block=info["block"], moves=info["moves"],
                ticks=info["ticks"], grid_bits=root.layout[1].angle_bits, inner_calls=calls,
                root=root.total(), inner_grid=inner, graph_class=graph,
                grid_allowance_class=root.total()+inner-graph, unchanged_non_grid=rest,
                induction=induction, total_class=root.total()+inner+rest)


def row(n, chunks=10):
    ours = counts(n, chunks)
    ref = upstream(n)
    rrz = int(ref["toffoli_class"])
    return dict(**ours, rrz_class=rrz, rrz_qubits=int(ref["qubits"]),
                outer_over_rrz=ours["root"]/rrz, over_rrz=ours["total_class"]/rrz)


def run(sizes, output, chunks=10):
    if version("qualtran") != "0.7.0" or version("snqft-resources") != "1.0.0":
        raise ValueError("use the pinned RRZ v1.0.0 environment")
    rows = []
    for n in sorted(set(sizes)):
        print(f"Counting {n:,} boxes", flush=True)
        rows.append(row(n, chunks))
        print(f"Full recursion / RRZ = {rows[-1]['over_rrz']:.5f}", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    save(output, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sizes", type=int, nargs="+")
    p.add_argument("--sensitivity", action="store_true", help="compare a fixed 20-chunk split")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    sizes, chunks, filename = ((SENSITIVITY, 20, "sensitivity.csv") if args.sensitivity
                               else (SIZES, 10, "extended.csv"))
    run(args.sizes or sizes, args.output or DATA/"qft_qualtran"/filename, chunks)
