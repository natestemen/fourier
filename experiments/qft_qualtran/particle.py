"""Fused walk call graph. See docs/qft/compiler/walk-tradeoff.md."""
from collections import Counter
from functools import lru_cache

from attrs import frozen
from qualtran import QUInt
from qualtran.bloqs import arithmetic as ar, basic_gates as g, mcmt

from .boolean import BooleanBloq
from .frontier import Ops
from .resources import Schedule, retained
from .walk import ColumnCDF, Correction, RankSelect, ReadWord, copy, walk


@frozen
class OffsetControls(BooleanBloq):
    """Mask the modular subtraction and the Hadamards by a successful draw."""
    L: int

    @property
    def widths(self):
        return dict(start=self.L, power=self.L.bit_length(), hit=1, offset=self.L, flags=self.L)

    def write(self, c, start, power, hit, offset, flags):
        t = Ops(c)
        copy(c, t.mask(hit[0], start), offset)
        for j, target in enumerate(flags):
            test = t.greater(power, t.constant(j, len(power)))
            c.copy(t.and2(hit[0], test), target)


def predicates(width, count):
    compare = ar.LinearDepthHalfLessThan(QUInt(width))
    yield compare, count
    yield compare.adjoint(), count


def flags(count):
    yield mcmt.And(), count
    yield mcmt.And().adjoint(), count


@lru_cache(maxsize=512)
def column(k, d, b):
    return ColumnCDF(k, d, b)


@lru_cache(maxsize=512)
def correction(k, d, b):
    return Correction(k, d, b)


@frozen
class ParticleWalk(Schedule):
    """One enabled slot. Public rank preparation and flag logic use budgets."""
    k: int
    d: int
    b: int

    @property
    def widths(self):
        cfg = walk.plan(self.k, self.d)
        _, groups, R = walk._widths(cfg, self.b)
        return dict(records=2*self.k*(self.d+self.b+(4*self.d+4).bit_length()+1),
                    active=self.k.bit_length(), enable=1, gradient=self.b+2,
                    signal=2*cfg.rank_bits+4+cfg.proposal_bits+(groups+2)*R)

    def operations(self):
        k, d, b = self.k, self.d, self.b
        cfg = walk.plan(k, d)
        _, groups, R = walk._widths(cfg, b)
        r, L, Q = cfg.rank_bits, cfg.proposal_bits, (groups+2)*R
        f, w = k.bit_length(), d+b+(4*d+4).bit_length()
        events = Counter(walk.schedule(cfg.rounds))
        launches = events["rank"]+events["inverse_rank"]
        phases = events["phase_L"]+events["phase_R"]
        yield from retained(ReadWord(k, w+1), events["open_y"])
        yield from retained(column(k, d, b), events["open_y"])
        yield from retained(ReadWord(k, w), events["open_x"])
        yield RankSelect(k), launches
        # The preceding endpoint is a wiring shift, with a zero word prepended.
        yield from retained(ReadWord(k, L+L.bit_length()), launches)
        yield from retained(OffsetControls(L), launches)
        yield ar.Add(QUInt(L)).adjoint(), events["rank"]
        yield ar.Add(QUInt(L)), events["inverse_rank"]
        yield correction(k, d, b), launches
        # The sign is kicked into |->. Coin Hadamards cancel when disabled.
        yield g.Hadamard(), (2*Q+2)*launches
        yield g.XGate(), 2*launches
        yield g.CHadamard(), (2*L+r)*launches
        yield mcmt.MultiControlZ((0,)*(r+L+4+Q)), phases
        yield g.ZGate(), events["phase_R"]
        yield g.CSwap(r), 1

        # Same public-prefix, validity and enable envelopes as the analytical walk.
        yield from predicates(f, 10*launches+1)
        yield from predicates(r, 2*r*launches)
        yield from flags((32+4*r)*launches)
        kicks = k.bit_count()-1
        yield ar.Add(QUInt(b+2)), kicks*launches
        yield g.CNOT(), (2*(96+32*r)+12*L+16+kicks*(12*(b+2)+2*(b+1)+2*(b+3)))*launches
