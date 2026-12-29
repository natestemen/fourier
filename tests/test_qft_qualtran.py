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
        for op, bits in ops:
            if isinstance(op, str):
                wires[bits[-1]] ^= int(all(wires[i] for i in bits[:-1]))
            else:
                values = [pack([wires[i] for i in word], 1) for word in bits]
                for word, value in zip(bits, run(op, *values), strict=True):
                    for j, i in enumerate(word):
                        wires[i] = value >> j & 1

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
            for q, moves in [(1, 1), (2, 2), (3, 1), (1, 3), (1, 4), (2, 6)]:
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


class Particle(unittest.TestCase):
    def test_native_particle(self):
        from experiments.qft_qualtran.walk import ColumnCDF, Correction
        check_decomposition(self, ColumnCDF(2, 3, 16), 34, 0, 1, 3, 0, 1, 0, 0)
        check_decomposition(self, Correction(2, 3, 16), 2, 3, 0, 0, 0, 4, 0, 1, 0, 0)

    def test_selection(self):
        from experiments.qft_qualtran.walk import ReadWord, RankSelect
        load = ReadWord(3, 2)
        check_decomposition(self, load, 1, 0b111001, 3)
        for i in range(4):
            self.assertEqual(run(load, i, 0b111001, 0)[2], (1, 2, 3, 0)[i])
        sel = RankSelect(3)
        ends = pack([1, 1, 5], 8)
        check_decomposition(self, sel, 4, ends, 1, 1, 0)
        for i in range(9):
            self.assertEqual(run(sel, i, ends, 1, 0, 0)[-2:], (2 if 0 < i < 5 else 0, i >= 5))
            self.assertEqual(run(sel, i, ends, 0, 2, 1)[-2:], (2, 1))

    def test_proposal_and_correction(self):
        from experiments.qft_qualtran.walk import ColumnCDF, Correction, walk
        k, d, b = 4, 4, 16
        x, y = [4, 6, 8], [5, 7]
        logs = gap_logs.logs(6, 3, d, b, x, y, 3)
        w = b+(4*d+4).bit_length()
        cfg = walk.plan(k, d)
        L = cfg.proposal_bits
        _, groups, R = walk._widths(cfg, b)
        for col, yl in zip(y+[None], list(logs[3:])+[0]):
            rows = walk.proposal(cfg, b, x, logs[:3], col, yl)
            result = run(ColumnCDF(k, d, b), pack(x, d), pack(logs[:3], w), 7, col or 0,
                         yl, col is None, 0, 0)
            ends = [sum(r.width for r in rows[:i]) for i in range(1, k+1)]
            self.assertEqual(result[-2:], (pack([r.power for r in rows], L.bit_length()),
                                           pack(ends, L+1)))
            for xi, xl, row in zip(x, logs, rows):
                gap = abs(row.signed_gap)
                numerator = walk.up._root(1 << (64*R+row.sigma), 6) << row.leading
                limits = [(numerator+gap-1)//gap, walk._constant(k, cfg.rounds, R)]
                limits += [walk._group_word(row.delta >> (4*i) & 15, 4*i-b-1, R)
                           for i in range(groups)]
                inputs = (xi, col or 0, xl, yl, col is None, row.power)
                oracle = Correction(k, d, b)
                success = pack([v-1 for v in limits], R)
                self.assertEqual(run(oracle, *inputs, success, 1, 0, 0)[-2:],
                                 (0, row.signed_gap < 0))
                for j, bound in enumerate(limits):
                    if bound < 1 << R:
                        coins = bound << (j*R)
                        self.assertEqual(run(oracle, *inputs, coins, 1, 0, 0)[-2], 1)
                        self.assertEqual(run(oracle, *inputs, coins, 0, 1, 1)[-2:], (1, 1))


    def test_fused_graph(self):
        from experiments.qft_qualtran.particle import ParticleWalk, OffsetControls, walk
        from experiments.qft_qualtran.resources import gates, toffoli_class
        from experiments.qft_qualtran.walk import ColumnCDF, RankSelect
        mask = OffsetControls(6)
        self.assertEqual(run(mask, 13, 3, 1, 0, 0)[-2:], (13, 7))
        self.assertEqual(run(mask, 13, 3, 0, 0, 0)[-2:], (0, 0))
        p = ParticleWalk(3, 4, 16)
        calls = p.build_call_graph(None)
        t = walk.plan(3, 4).rounds
        self.assertEqual(calls[ColumnCDF(3, 4, 16)], t+1)
        self.assertEqual(calls[RankSelect(3)], 2*t+1)
        self.assertEqual(gates(p).measurement, gates(p).and_bloq)
        if importlib.util.find_spec("snqft"):
            from snqft.costs import toffoli_class as reference
            self.assertEqual(toffoli_class(gates(p)), reference(gates(p)))


class Grid(unittest.TestCase):
    def test_sort_and_adapters(self):
        from experiments.qft_qualtran.boundary import SortedCopy, ScanStep, MatchTransfer
        check_decomposition(self, SortedCopy(4, 2), 0b00101101, 1)
        check_decomposition(self, SortedCopy(4, 2, True), 0b00101101, 1)
        for values in ([1], [4, 1], [9, 4, 5, 2, 3, 1, 4, 6], list(reversed(range(16)))):
            for compact in (False, True):
                b = SortedCopy(len(values), 4, compact)
                dirty = 47 % (1 << b.widths["result"])
                self.assertEqual(run(b, pack(values, 4), dirty)[-1], pack(sorted(values), 4) ^ dirty)
        step = ScanStep(5)
        self.assertEqual(run(step, 6, 1, 7, 0)[-1], 13)
        self.assertEqual(run(step, 6, 0, 7, 0)[-1], 7)
        for live in (0, 1):
            for key in (1, 2):
                self.assertEqual(run(MatchTransfer(2), key, 1, live, 93, 7)[-1],
                                 7 ^ (93 if live and key == 1 else 0))

    def test_pending(self):
        from experiments.qft_qualtran.boundary import PendingHit
        for n in range(1, 12):
            b = PendingHit(n)
            for i in range(n):
                self.assertEqual(run(b, i, 1, 1 << i, 0)[2:], (0, 1))
                self.assertEqual(run(b, i, 0, 1 << i, 0)[2:], (1 << i, 0))
                self.assertEqual(run(b, i, 1, 0, 1)[2:], (1 << i, 0))

    def test_grid_cost(self):
        from experiments.qft_qualtran.grid import OuterGrid, gates, toffoli_class
        from qualtran.resource_counting import QubitCount
        gate = OuterGrid(100, 2)
        gc = gates(gate)
        parts = gate.breakdown()
        self.assertEqual(sum(parts.values()), toffoli_class(gc))
        self.assertEqual(gc.and_bloq, gc.measurement)
        self.assertEqual(parts["walk"], 461240634)
        self.assertEqual(parts["pending"], sum((2*t.hits-1)*n for _, t, n in gate.regions))
        self.assertEqual(sum(gate.allowances().values())+toffoli_class(gc), gate.total())
        with self.assertRaises(NotImplementedError):
            get_cost_value(gate, QubitCount())

    def test_archived_rows(self):
        from experiments.qft_qualtran.benchmark import read, recursive_row, outer_row
        from experiments.qft_qualtran.grid import OuterGrid
        def row(name):
            return next(read(name))
        ref = row("qft_qualtran/outer.csv")
        actual = outer_row(OuterGrid(100, 2), int(ref["rrz_class"]), False)
        self.assertEqual({k: str(v) for k, v in actual.items()}, ref)
        first = next(r for r in read("qft_recursive/detail.csv") if r["family"] == "full_ladder")
        expected = next(r for r in read("qft_qualtran/recursive.csv") if r["family"] == "full_ladder")
        actual = recursive_row(first, False)
        self.assertEqual({k: str(v) for k, v in actual.items()}, expected)


class LargeCounts(unittest.TestCase):
    def test_lookup_breaks(self):
        from experiments.qft_qualtran.large_tables import breaks, pair_cost, tables
        for n, w, e in [(128, 19, 6), (1029, 57, 7), (100_000_000, 99, 7)]:
            edges, charges = breaks(n, w, e)
            if n < 2000:
                probes = range(2*n+1)
            else:
                # Check both sides of every reported jump at large width.
                probes = sorted({int(x)+offset for x in edges for offset in (-1, 0) if x+offset >= 0})
            for bound, price in zip(probes, pair_cost(list(probes), edges, charges), strict=True):
                expected = (0 if bound < 2 else 2*bound.bit_length()+1+
                            tables._lookup(bound, w, e)[0].ands)
                self.assertEqual(price, expected)

    def test_batched_tables(self):
        from experiments.qft_qualtran.large_tables import star_cost, signed_cost, tables
        for n in (3, 15, 32, 127, 1024):
            d, b = (2*n).bit_length(), 26
            for k in (2, min(n, 5), min(n, 17)):
                star = StarLogs(n, k, b)
                native, legacy = star_cost(n, k, d, b)
                self.assertEqual(native, star.profile.products)
                self.assertEqual(2*star.widths["logs"], star.profile.copies)
                self.assertEqual(legacy, tables.star(n, k, d, b, retain=True).toffoli)
                for cap in range(1, k+1):
                    self.assertEqual(signed_cost(n, cap, k, d, b),
                                     tables.signed(n, cap, d, b, retain=True).toffoli)

    def test_compressed_clock_and_frontier(self):
        from experiments.qft_qualtran.extend import difference_products, options, packed
        from experiments.qft_qualtran.decoder import index_ones
        for n, m in [(3, 2), (15, 3), (127, 10), (512, 7), (9999, 10)]:
            k = packed._schedule(n, m, packed.EPS)[1].mode_cap
            self.assertEqual(index_ones(n), sum(i.bit_count() for i in range(n)))
            self.assertEqual(tuple(options(n, m, k)), packed._options(n, m))
            for vertex in (False, True):
                gate = Difference(k, (2*n).bit_length(), vertex)
                self.assertEqual(difference_products(gate), gate.profile.products)

    def test_new_counter_reproduces_large_archives(self):
        from experiments.qft_qualtran.benchmark import read
        from experiments.qft_qualtran.extend import counts
        for row in read("qft_qualtran/recursive.csv"):
            if row["family"] == "full_ladder" and int(row["n"]) >= 100_000:
                actual = counts(int(row["n"]), int(row["chunks"]))
                for key in actual.keys() & row.keys():
                    self.assertEqual(str(actual[key]), row[key], key)
