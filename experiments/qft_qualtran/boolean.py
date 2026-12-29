"""Emit clean XOR oracles as Qualtran Bloqs and count their primitive calls.

Work is a classical function of coherent inputs. Compute on a private tape,
XOR answers into arbitrary targets and reverse. Never measure a live input.
"""
from collections import Counter
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from qualtran import Bloq, QAny, QBit, Signature
from qualtran.bloqs.basic_gates import CNOT, TwoBitCSwap, XGate
from qualtran.bloqs.mcmt import And
from qualtran.resource_counting import QubitCount


@dataclass(frozen=True)
class Profile:
    work: int = 0
    x: int = 0
    cx: int = 0
    products: int = 0
    copies: int = 0
    swaps: int = 0

    def __add__(self, other):
        return Profile(*(getattr(self, k)+getattr(other, k) for k in vars(self)))

    def __rmul__(self, count):
        return Profile(*(count*v for v in vars(self).values()))

    def graph(self):
        # Each CCX on a private tape is AND to a retained wire then CNOT.
        # Unwind that CNOT before the measurement-assisted AND inverse.
        calls = {And(): self.products, And().adjoint(): self.products,
                 CNOT(): 2*(self.cx+self.products)+self.copies,
                 XGate(): 2*self.x, TwoBitCSwap(): self.swaps}
        return {b: n for b, n in calls.items() if n}


class Tape:
    """Little-endian bit indices, with optional emission into a BloqBuilder."""

    def __init__(self, start=0, trace=False):
        self.start = self.n = start
        self.ops = [] if trace else None
        self.middle = []
        self.tally = Counter()

    def allocate(self, n):
        self.n += n
        return tuple(range(self.n-n, self.n))

    def _record(self, name, bits):
        self.tally[name] += 1
        if self.ops is not None:
            self.ops.append((name, bits))

    def x(self, a):
        self._record("x", (a,))

    def cx(self, a, b):
        self._record("cx", (a, b))

    def ccx(self, a, b, c):
        self._record("products", (a, b, c))

    def invoke(self, oracle, *args):
        """Self-inverse child with private scratch, also called when unwinding.

        Its parent must account for the two calls in its Qualtran graph.
        """
        if self.ops is not None:
            if tuple(map(len, args)) != tuple(oracle.widths.values()):
                raise ValueError("wrong child arguments")
            self.ops.append((oracle, args))

    def copy(self, a, b):
        self.tally["copies"] += 1
        if self.ops is not None:
            self.middle.append((CNOT(), (a, b)))

    def swap(self, flag, a, b):
        self.tally["swaps"] += 1
        if self.ops is not None:
            self.middle.append((TwoBitCSwap(), (flag, a, b)))

    @property
    def profile(self):
        return Profile(work=self.n-self.start, **self.tally)

    def emit(self, bb, wires):
        if self.ops is None:
            raise ValueError("trace required for decomposition")
        work = [bb.allocate(dtype=QBit()) for _ in range(self.n-self.start)]
        wires.extend(work)
        products = []

        def step(op, bits, undo):
            if isinstance(op, Bloq):
                inputs = {name: bb.join(np.array([wires[i] for i in reversed(word)]),
                                        dtype=QAny(len(word)))
                          for name, word in zip(op.widths, bits, strict=True)}
                out = bb.add_d(op, **inputs)
                for name, word in zip(op.widths, bits, strict=True):
                    for i, q in zip(reversed(word), bb.split(out[name]), strict=True):
                        wires[i] = q
            elif op == "x":
                i, = bits
                wires[i] = bb.add(XGate(), q=wires[i])
            elif op == "cx":
                i, j = bits
                wires[i], wires[j] = bb.add(CNOT(), ctrl=wires[i], target=wires[j])
            else:
                i, j, k = bits
                if undo:
                    temp = products.pop()
                    temp, wires[k] = bb.add(CNOT(), ctrl=temp, target=wires[k])
                    pair = bb.add(And().adjoint(), ctrl=np.array([wires[i], wires[j]]), target=temp)
                else:
                    pair, temp = bb.add(And(), ctrl=np.array([wires[i], wires[j]]))
                    temp, wires[k] = bb.add(CNOT(), ctrl=temp, target=wires[k])
                    products.append(temp)
                wires[i], wires[j] = pair

        for op, bits in self.ops:
            step(op, bits, False)
        for gate, bits in self.middle:
            if isinstance(gate, CNOT):
                step("cx", bits, False)
            else:
                i, j, k = bits
                wires[i], wires[j], wires[k] = bb.add(
                    gate, ctrl=wires[i], x=wires[j], y=wires[k])
        for op, bits in reversed(self.ops):
            step(op, bits, True)
        assert not products
        for q in wires[self.start:]:
            bb.free(q)
        return wires[:self.start]


class BooleanBloq(Bloq):
    """Outputs are XOR targets, or a mutable payload permutation in the middle."""

    @cached_property
    def signature(self):
        return Signature.build_from_dtypes(**{k: QAny(w) for k, w in self.widths.items()})

    def program(self, trace):
        c = Tape(trace=trace)
        regs = {name: c.allocate(n) for name, n in self.widths.items()}
        c.start = c.n
        self.write(c, **regs)
        return c

    @cached_property
    def profile(self):
        return self.program(False).profile

    def build_call_graph(self, ssa):
        return self.profile.graph()

    def my_static_costs(self, cost_key):
        if isinstance(cost_key, QubitCount):
            return sum(self.widths.values())+self.profile.work+self.profile.products
        return NotImplemented

    def build_composite_bloq(self, bb, **soqs):
        wires = [q for name in self.widths for q in reversed(bb.split(soqs[name]))]
        result = self.program(True).emit(bb, wires)
        offset, out = 0, {}
        for name, n in self.widths.items():
            out[name] = bb.join(np.array(result[offset:offset+n][::-1]), dtype=QAny(n))
            offset += n
        return out


def chunks(word, w):
    if not w or len(word) % w:
        raise ValueError("incompatible word size")
    return [word[i:i+w] for i in range(0, len(word), w)]
