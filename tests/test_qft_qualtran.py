"""Optional circuit-level checks in RRZ's pinned Qualtran environment."""
import importlib.util
import unittest
from dataclasses import astuple

if importlib.util.find_spec("qualtran") is None:
    raise unittest.SkipTest("run with Qualtran 0.7.0")

from qualtran.bloqs.basic_gates import CNOT
from qualtran.resource_counting import QECGatesCost, get_cost_value

from experiments import gap_logs, packed_pulses
from experiments.qft_qualtran.decoder import Directory, Decode
from experiments.qft_qualtran.frontier import Difference, Window
from experiments.qft_qualtran.logs import StarLogs


def pack(values, w):
    return sum((int(x) % (1 << w)) << (i*w) for i, x in enumerate(values))


def unpack(word, widths):
    out = []
    for w in widths:
        out.append(word % (1 << w))
        word >>= w
    return tuple(out)


def run(b, *args):
    """Evaluate larger tapes without materializing Qualtran's soquet graph."""
    c = b.program(True)
    assert c.profile == b.profile, (c.profile, b.profile)
    widths = list(b.widths.values())
    wires = [arg >> i & 1 for arg, w in zip(args, widths, strict=True) for i in range(w)]
    wires.extend([0]*c.profile.work)

    def apply(ops):
        for _, bits in ops:
            wires[bits[-1]] ^= int(all(wires[i] for i in bits[:-1]))

    apply(c.ops)
    for gate, bits in c.middle:
        if isinstance(gate, CNOT):
            wires[bits[1]] ^= wires[bits[0]]
        else:
            flag, i, j = bits
            if wires[flag]:
                wires[i], wires[j] = wires[j], wires[i]
    apply(reversed(c.ops))
    assert not any(wires[c.start:])
    return unpack(pack(wires[:c.start], 1), widths)


def check_decomposition(test, b, *args):
    cb = b.decompose_bloq()
    test.assertEqual(get_cost_value(cb, QECGatesCost()), get_cost_value(b, QECGatesCost()))
    test.assertEqual(cb.call_classically(**dict(zip(b.widths, args))), run(b, *args))


class Oracles(unittest.TestCase):
    def test_native_decompositions(self):
        check_decomposition(self, Window(3, 1, 2), 1, 2, 0x321, 0)
        check_decomposition(self, Difference(1, 2, False), 5, 6, 0)
        check_decomposition(self, StarLogs(3, 2, 3), 226, 2, 7)
        check_decomposition(self, Decode(2, 1, 1, 1, 1), 0, 21, 0, 1)
        check_decomposition(self, Directory(2, 1, 1, 1, 1, True), 16, 16, 0, 0)

    def test_logs(self):
        for n, k, b, x, y, active in [
            (3, 2, 3, [2, 4], [3], 2),
            (9, 4, 7, [6, 8, 11, 13], [7, 10, 12], 4),
            (20, 5, 6, [16, 20, 24, 0, 0], [18, 22, 0, 0], 3),
            (37, 4, 6, [0]*4, [0]*3, 0),
            (513, 2, 7, [1, 769], [513], 2),
        ]:
            d = (2*n).bit_length()
            w = b+(4*d+4).bit_length()
            expected = gap_logs.logs(n, k, d, b, x, y, active)
            self.assertEqual(run(StarLogs(n, k, b), pack(x+y, d), active, 11)[-1],
                             pack(expected, w) ^ 11)

    def test_window_writeback(self):
        for n, k in [(3, 2), (8, 1), (17, 3), (21, 4)]:
            d = (2*n).bit_length()
            gate = Window(n, k, d)
            bank = pack(range(1, n+1), 2*d)
            for i in range(n):
                length = min(n-i, 2*k)
                result = run(gate, i, length, bank, 0)
                self.assertEqual(result[-1], pack(range(i+1, i+length+1), 2*d))
                closed = run(gate.adjoint(), *result[:-1], result[-1] ^ 1)
                self.assertEqual(closed, (i, length, bank ^ (1 << (i*2*d)), 0))

    def test_difference(self):
        for x, y in [([9, 7, 5], [7, 4, 0]), ([], [0]), ([9, 3], [9, 3])]:
            left, right = [pack([16+a for a in v], 5) for v in (x, y)]
            diff = sorted(set(x) ^ set(y), reverse=True)
            edge = pack([i+1 for i in diff], 4)
            self.assertEqual(run(Difference(2, 4, False), left, right, 0)[2], edge)
            self.assertEqual(run(Difference(2, 4, True), left, edge, 0)[2], right)

    def test_clock(self):
        images, domains = ((3, 2, 1), (2, 1)), ((2, 2, 1, 1), (3,))
        s, k, capacity = 5, 4, 9

        def runs(items):
            return pack([x for i, r in enumerate(items) for x in (r.band, i+1, r.length)], s)

        for second in (True, False):
            for q, moves in [(1, 1), (2, 2), (3, 1)]:
                args = images, domains, 6, q, moves, second
                ref = packed_pulses.program(*args)
                rows, cols = ref.rows, ref.columns
                directory = Directory(s, capacity, k, q, moves, second)
                h, v = run(directory, runs(rows), runs(cols), 0, 0)[2:]
                table = packed_pulses.directory(*args)
                for i, expected in enumerate(table.columns):
                    col = unpack(v >> (i*13*s), (s, s, 2*s, 2*s, s, s, 2*s, s, s, s))
                    self.assertEqual(col, astuple(expected)+(i+1, cols[i].length))
                gate = Decode(s, capacity, capacity, q, moves)
                for tick, pulse in enumerate(ref.pulses):
                    j = pulse.column-len(rows)
                    expected = ((pulse.row+1, rows[pulse.row].length, j+1, cols[j].length,
                                 pulse.hit, pulse.offset, True, pulse.first, pulse.last,
                                 pulse.step_back) if pulse.active else (0,)*10)
                    expected += tuple(x for i in pulse.rewind for x in (i+1, rows[i].length))
                    expected += (0, 0)*(moves-len(pulse.rewind))
                    out = run(gate, tick, h, v, 0)[-1]
                    self.assertEqual(unpack(out, gate.command_widths), expected)
                self.assertEqual(run(gate, table.ticks, h, v, 0)[-1], 0)
