"""Resource-only schedules. Each edge names a circuit or another schedule."""
from collections import Counter
from functools import cached_property, lru_cache

from qualtran import Bloq, Signature
from qualtran.bloqs.basic_gates import CNOT
from qualtran.resource_counting import QECGatesCost, QubitCount, get_cost_value


class Schedule(Bloq):
    """A cost call graph, without a claim about wire lifetimes or a unitary."""

    @cached_property
    def signature(self):
        return Signature.build(**self.widths)

    def build_call_graph(self, ssa):
        calls = Counter()
        for gate, count in self.operations():
            calls[gate] += count
        return dict(+calls)

    def my_static_costs(self, cost_key):
        if isinstance(cost_key, QubitCount):
            raise NotImplementedError("resource schedule has no global workspace allocation")
        return NotImplemented


def retained(oracle, count, *, copies=None):
    """Open a private tape, XOR out the fields, use them and uncopy before reversal.

    The reversal inside the oracle already pays for clearing all private work.
    This transformation is applicable only through uses preserving the sources
    and the copied fields. It does not apply to a mutable window.
    """
    yield oracle, count
    yield CNOT(), count*(oracle.profile.copies if copies is None else copies)


@lru_cache(maxsize=4096)
def gates(b):
    return get_cost_value(b, QECGatesCost())


def toffoli_class(gc):
    """RRZ v1.0.0 snqft.costs.toffoli_class. Rotations are kept separate."""
    return int(gc.toffoli + gc.and_bloq + gc.cswap + gc.t//4)
