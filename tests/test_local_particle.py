"""Check the common-coin launches, overlap and all non-signal work."""
from itertools import accumulate
from math import pi, prod, sin, sqrt
from random import Random

import numpy as np
import pytest

from experiments.direct_clifford_cost import _finite
from experiments.fast_log_masses import _log_entry
from experiments.local_particle import (
    Record, _floor_log, _hadamard, _scale_log, emit_launch, intervals, price,
)
from experiments.reversible_gate_ir import Circuit, basis_index


def _data(nodes, b):
    x, y = nodes[::2], nodes[1::2]

    def weights(a, other):
        return tuple(prod(abs(v-w) for w in other)/prod(abs(v-w) for w in a if v != w)
                     for v in a)

    def logs(a, other):
        return tuple((sum(_log_entry(abs(v-w), b+16) for w in other)
                      - sum(_log_entry(abs(v-w), b+16) for w in a if v != w)
                      + (1 << 15)) >> 16 for v in a)

    alpha, beta = weights(x, y), weights(y, x)
    A = np.array([[sqrt(a*c)/(u-v) for v, c in zip(y, beta)]+[sqrt(a)]
                  for u, a in zip(x, alpha)])
    return (x, y, logs(x, y), logs(y, x)), A


def test_logarithm_envelope_all_small_gaps():
    for j in range(1, 1 << 15):
        n = 2**(_floor_log(j)/16)
        assert n <= j
        assert j <= (17/16)*2**(1/16)*n


@pytest.mark.parametrize("b", [16, 24, 40])
def test_rounded_overlap_and_amplification_with_padding(b):
    d = 15
    rng = Random(1234)
    for k in (1, 2, 5, 8, 23, 141):
        cfg = price(k, d, b, 1)
        t = cfg.rounds
        scale = sin(pi/(4*t+2))
        for length in sorted(set((1, k//2+1, k))):
            nodes = tuple(sorted(rng.sample(range(1 << d), 2*length-1)))
            data, a = _data(nodes, b)
            tab = intervals(k, d, b, *data)
            m = 1 << cfg.coin_bits
            overlap = np.array([[cell.sign*cell.accepted/m for cell in row] for row in tab])
            assert np.linalg.norm(overlap-scale*a, 2) <= 2.1/(1 << b)
            u, sv, v = np.linalg.svd(overlap)
            angle = (2*t+1)*np.arcsin(sv)
            err = np.linalg.norm((u*np.sin(angle)) @ v - a, 2)
            assert err+np.max(abs(np.cos(angle))) < 40*t/(1 << b)


def test_high_precision_signed_threshold_error():
    b, k, d = 80, 141, 15
    cfg = price(k, d, b, 1)
    # Exact pair masses and interval arithmetic independent of the log table.
    from decimal import Decimal, localcontext
    with localcontext() as ctx:
        ctx.prec = 90
        p = Decimal("3.14159265358979323846264338327950288419716939937510582097494")
        angle = p/(4*cfg.rounds+2)
        scale = term = angle
        for j in range(1, 15):
            term *= -angle**2 / (2*j*(2*j+1))
            scale += term
        data, _ = _data((0, 1, 33, 512, 1000, 30000, 32767), b)
        x, y = data[:2]

        def exact(node, own, other):
            return (Decimal(prod(abs(node-v) for v in other))
                    / prod(abs(node-v) for v in own if node != v)).sqrt()

        for row, xi in zip(intervals(k, d, b, *data), x, strict=True):
            for pair, yj in zip(row, y+(None,), strict=True):
                target = scale*exact(xi, x, y)
                if yj is not None:
                    target *= exact(yj, y, x)/(xi-yj)
                value = Decimal(pair.sign*pair.accepted)/(1 << cfg.coin_bits)
                assert abs(value-target) < 2*abs(target)/(1 << b)+Decimal(1)/(1 << cfg.coin_bits)


def test_controlled_coin_gate_is_phase_correct():
    c = Circuit()
    control, target = c.allocate(2)
    _hadamard(c, control, target)
    for enabled in (0, 1):
        for src in (0, 1):
            i = enabled+2*src
            after = c.simulate({i: 1})
            want = {1: 2**-0.5, 3: (-1)**src*2**-0.5} if enabled else {i: 1}
            for dst in range(4):
                assert abs(after.get(dst, 0)-want.get(dst, 0)) < 1e-14


def _launch(k, d, b, column):
    cfg = price(k, d, b, 1)
    c = Circuit()
    u = b+4+(4*d+4).bit_length()+3
    r = max(1, (k-1).bit_length())
    xs, ys = [[Record(c.allocate(d), c.allocate(u), *c.allocate(2))
               for _ in range(k)] for _ in range(2)]
    row, col = c.allocate(r), c.allocate(r)
    coin = c.allocate(cfg.coin_bits)
    flags = c.allocate(4)
    emit_launch(c, xs, ys, b, row, col, coin, *flags, column=column, prepare=False)
    return c, xs, ys, row, col, coin, flags


def _execute(c, inputs):
    """Parallel Boolean basis simulation including sign gates."""
    lanes = [0]*c.qubit_count
    for i, word in enumerate(inputs):
        while word:
            q = word & -word
            lanes[q.bit_length()-1] |= 1 << i
            word -= q
    signs = 0
    mask = (1 << len(inputs))-1
    for g in c.gates:
        if g.op == "z":
            signs ^= lanes[g.wires[-1]]
        else:
            assert g.op in ("x", "cx", "ccx")
            flip = mask
            for src in g.wires[:-1]:
                flip &= lanes[src]
            lanes[g.wires[-1]] ^= flip
    outputs = [0]*len(inputs)
    for j, lane in enumerate(lanes):
        while lane:
            i = lane & -lane
            outputs[i.bit_length()-1] |= 1 << j
            lane -= i
    return outputs, signs


@pytest.mark.parametrize("column", [True, False])
def test_literal_launch_boundary_offsets_sign_and_adjoint(column):
    d, k, b = 5, 4, 16
    c, xs, ys, row, col, coin, flags = _launch(k, d, b, column)
    cfg = price(k, d, b, 1)
    data, _ = _data((0, 1, 8, 13, 21), b)
    tab = intervals(k, d, b, *data)
    n = len(tab)
    u = len(xs[0].weight)
    source, partner = (col, row) if column else (row, col)
    fixed = []
    for nodes, positions, logs, scaling in [(xs, data[0], data[2], True),
                                            (ys, data[1], data[3], False)]:
        for j, node in enumerate(nodes):
            tag = ((logs[j] << 4) + (_scale_log(cfg.rounds, b) if scaling else 0)
                   if j < len(positions) else 0)
            fixed.extend([(node.coord, positions[j] if j < len(positions) else 0),
                          (node.weight, tag % (1 << u)),
                          ((node.live,), int(j < n)),
                          ((node.star,), int(not scaling and j == n-1))])
    tin, tout, signs = [], [], 0
    for active in (0, 1):
        for index in range(k):
            line = ((list(zip(*tab))[index] if column else tab[index])
                    if index < n and active else ())
            scale = 1 << (cfg.coin_bits-cfg.coarse_bits)
            ends = list(accumulate(v.slots*scale for v in line))
            starts = [0]+ends
            probes = {0, (1 << cfg.coin_bits)-1}
            for j, entry in enumerate(line):
                probes.update((starts[j], ends[j]-1, starts[j]+entry.accepted))
                if entry.accepted:
                    probes.add(starts[j]+entry.accepted-1)
            for z in probes:
                common = fixed+[(source, index), ((flags[-1],), active)]
                tin.append(basis_index(common+[(coin, z)]))
                if not ends or z >= ends[-1]:
                    out = [(coin, z), ((flags[int(column)],), active)]
                else:
                    j = next(i for i, end in enumerate(ends) if z < end)
                    res = z-starts[j]
                    bad = int(column and res >= line[j].accepted)
                    signs |= int(column and line[j].sign < 0) << len(tout)
                    out = [(coin, res), (partner, j), ((flags[2],), bad)]
                tout.append(basis_index(common+out))
    assert _execute(c, tin) == (tout, signs)
    assert _execute(c.inverse(), tout) == (tin, signs)
    # Dirty signal states must also leave no auxiliary work.
    rng = Random(233)
    last_bit = flags[-1].index+1
    words = [rng.getrandbits(last_bit) for _ in range(24)]
    out, a = _execute(c, words)
    assert all(word.bit_length() <= last_bit for word in out)
    assert _execute(c.inverse(), out) == (words, a)


@pytest.mark.parametrize("k,d,b", [(1, 1, 16), (3, 7, 21), (7, 15, 64)])
def test_emitted_launch_cost_including_conditional_hadamards(k, d, b):
    total = sum(_finite(_launch(k, d, b, side)[0].gate_counts).total for side in (False, True))
    cfg = price(k, d, b, 1)
    assert (2*cfg.rounds+1)*(total+26*cfg.coin_bits) < cfg.per_particle


def test_invalid_and_empty():
    assert intervals(2, 3, 16, (), (), (), ()) == ()
    with pytest.raises(ValueError):
        intervals(2, 4, 32, (0, 2), (2,), (0, 1), (1,))
    with pytest.raises(ValueError):
        price(5, 2, 16, 1)
