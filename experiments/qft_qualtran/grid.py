"""Packed outer grid. Separate the Qualtran graph from unported allowances."""
from collections import Counter
from functools import cached_property, lru_cache

from attrs import frozen
from qualtran.bloqs.basic_gates import XGate

from .. import qft_grid as packed
from ..qft_recursive_cost import ROOT
from ..qft_recursive_grid import grid
from .boundary import MatchTransfer, PendingHit, ScanStep, SortedCopy
from .decoder import Decode, Directory
from .frontier import Difference, Window
from .logs import StarLogs
from .particle import ParticleWalk
from .resources import Schedule, gates, retained, toffoli_class


@lru_cache(maxsize=128)
def difference(k, d, vertex):
    return Difference(k, d, vertex)


@lru_cache(maxsize=256)
def logs(n, k, b):
    return StarLogs(n, k, b)


def windows(n, k, d, count):
    opening = Window(n, k, d)
    yield opening, count
    yield opening.adjoint(), count


@frozen
class Frontier(Schedule):
    """One turn and all its move slots, or all the endpoint operations."""
    n: int
    k: int
    d: int
    moves: int = 0
    runs: int = 0

    @property
    def widths(self):
        return dict(banks=4*self.n*self.d, vertex=2*self.k*(self.d+1),
                    addresses=2*self.d*(self.moves+3))

    def operations(self):
        n, k, d = self.n, self.k, self.d
        if self.runs:
            # Before/after both regions, with axis-independent addresses.
            moves, turns = 8*n, 2*self.runs
            yield from windows(2*n, k, d, moves)
            yield from windows(n, k, d, turns)
            yield XGate(), 4*(d+1)
        else:
            # Two axes, separate entry/exit windows. A V step and B H steps.
            moves, turns = self.moves+1, 4
            yield from windows(n, k, d, moves+turns)
        yield difference(k, d, True), 2*moves+turns
        yield difference(k, d, False), turns


@frozen
class Positions(Schedule):
    """Capacity model of the position-map joins. Pass counts remain allowances."""
    n: int
    slots: int

    @property
    def widths(self):
        return dict(records=self.size*16*self.s, slots=self.slots*4*self.s)

    @property
    def size(self):
        return 1 << (8*self.n-1).bit_length()

    @property
    def s(self):
        return self.n.bit_length()+2

    def operations(self):
        # 4 boundaries x 2 directions x 8 groups x 8 passes.
        yield from retained(SortedCopy(self.size, 16*self.s), 512)
        yield from retained(ScanStep(2*self.s), 20*512*self.size)
        yield MatchTransfer(self.s), 4*self.n*self.slots


@frozen
class Tick(Schedule):
    n: int
    k: int
    d: int
    b: int
    q: int
    moves: int
    hits: int

    @property
    def widths(self):
        s = self.n.bit_length()+2
        return dict(frontier=4*self.n*self.d+2*self.k*(self.d+1), hits=self.hits,
                    tick=2*s, directory=16*s*self.n, gradient=self.b+2)

    def groups(self):
        s = self.n.bit_length()+2
        yield "decoder", retained(Decode(s, self.n, self.n, self.q, self.moves), 1)
        yield "pending", [(PendingHit(self.hits), 1)]
        yield "frontier", [(Frontier(self.n, self.k, self.d, self.moves), 1)]
        star = logs(self.n, self.k, self.b)
        # Each of the two alignment tags writes the output once.
        yield "star", retained(star, 1, copies=2*star.widths["logs"])
        yield "walk", [(ParticleWalk(self.k, self.d, self.b), self.q)]

    def operations(self):
        for _, ops in self.groups():
            yield from ops


@frozen
class OuterGrid(Schedule):
    """Qualtran components at the archived split, width and clock.

    This is the grid itself. Descendant transforms, skew actions, the global
    gradient state and the items in allowances() are outside this graph.
    """
    n: int
    chunks: int
    tol: object = ROOT

    @cached_property
    def prior(self):
        return grid(self.n, self.chunks, self.tol)

    @property
    def grid_info(self):
        return self.prior[1]

    @cached_property
    def layout(self):
        return packed._schedule(self.n, self.chunks, 4*self.tol)

    @cached_property
    def regions(self):
        g, c = self.layout
        info = self.grid_info
        q, moves = info["block"], info["moves"]
        for_both = tuple(packed.sw.limits(g.n, g.chunks, q, moves, second)
                         for second in (False, True))
        assert sum(limit.pulses for limit in for_both) == info["ticks"]
        return tuple((Directory(g.n.bit_length()+2, g.n, c.mode_cap, q, moves, second),
                      Tick(g.n, c.mode_cap, c.bits, c.angle_bits, q, moves, max(1, limit.cells)),
                      limit.pulses) for second, limit in enumerate(for_both))

    @property
    def widths(self):
        g, c = self.layout
        s = self.n.bit_length()+2
        return dict(seeds=6*s*self.n, frontier=4*self.n*c.bits+2*c.mode_cap*(c.bits+1),
                    hits=g.cells, slots=4*s*c.steps, gradient=c.angle_bits+2)

    def groups(self):
        g, c = self.layout
        for directory, tick, count in self.regions:
            yield "directory", retained(directory, 1)
            yield "tick", [(tick, count)]
        yield "endpoints", [(Frontier(g.n, c.mode_cap, c.bits, runs=c.runs), 1)]
        yield "positions", [(Positions(g.n, c.steps+g.cells), 1)]

    def operations(self):
        for _, group in self.groups():
            yield from group

    def allowances(self):
        """Remaining analytical pieces. Preserve the earlier /15 only here."""
        g, c = self.layout
        old = self.grid_info
        s = g.n.bit_length()+2
        # Scalar/slice control remains conservative even though some scalar
        # gates are now also in Decode. The pending-hit tree has been replaced.
        residual = (old["geometry_ct"]+old["toggle_ct"]+old["launches_ct"]
                    +10000*s*s*old["ticks"])
        return dict(strips=2000*s*(c.steps*c.mode_cap+c.steps//2*c.mode_cap),
                    indices=256*s*(c.steps+g.cells), placements=old["placements"],
                    transfer=old["transfer"], signed=old["signed"], other_ct_class=residual//15)

    def breakdown(self):
        """Reconcile the hierarchical count against a flat sum by function."""
        amounts = Counter()
        for name, ops in self.groups():
            for gate, count in ops:
                if isinstance(gate, Tick):
                    for key, children in gate.groups():
                        amounts[key] += count*sum(n*toffoli_class(gates(b)) for b, n in children)
                elif isinstance(gate, Positions):
                    for b, n in gate.operations():
                        key = "adapters" if isinstance(b, MatchTransfer) else "positions"
                        amounts[key] += n*count*toffoli_class(gates(b))
                else:
                    amounts[name] += count*toffoli_class(gates(gate))
        assert sum(amounts.values()) == toffoli_class(gates(self))
        return dict(amounts)

    def total(self):
        return toffoli_class(gates(self))+sum(self.allowances().values())
