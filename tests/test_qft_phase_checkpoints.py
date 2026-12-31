"""Replay short private tapes and the checkpoint schedule in the pinned environment."""
import importlib.util
import unittest
from random import Random

if any(importlib.util.find_spec(name) is None for name in ("snqft", "qualtran")):
    raise unittest.SkipTest("use the isolated RRZ v1.0.0 environment")

from snqft.grow import GrowWidths, grow_slots, oracles, step_model, weights
from snqft.reversible import ONE, compile_program

from experiments.qft_qualtran.phase_small import DATA, read, tapes


def _replay(program, inputs):
    """Basis action of a retained tape using distinct wires for every node."""
    data = [(v >> j) & 1 for v, n in zip(inputs, program.widths, strict=True) for j in range(n)]
    wires = data+[0]*len(program.ops)

    def bit(i):
        return wires[i] if i >= 0 else int(i == ONE)

    def toggle(i, affine_only=False):
        gate, args = program.ops[i]
        x = bit(args[0])
        if gate == "and":
            if affine_only:
                return
            x &= bit(args[1])
        elif gate == "xor":
            x ^= bit(args[1])
        else:
            assert gate == "not"
            x ^= 1
        wires[program.nin+i] ^= x

    def answer():
        return sum(bit(w) << j for j, w in enumerate(program.output))

    order = range(len(program.ops))
    for i in order:
        toggle(i)
    result = answer()
    original = wires.copy()
    for i in reversed(order):
        toggle(i, True)
    assert all(wires[program.nin+i] == 0 for i, (op, _) in enumerate(program.ops)
               if op != "and")
    for i in order:
        toggle(i, True)
    assert wires == original and result ^ answer() == 0
    for i in reversed(order):
        toggle(i)
    assert wires[:program.nin] == data and not any(wires[program.nin:])
    return result


class Checkpoints(unittest.TestCase):
    def test_and_only_tapes(self):
        rng = Random(111)
        for gate in oracles(GrowWidths.of(20, 12, 6)):
            p = compile_program(gate.kind, gate.w, gate.b)
            for _ in range(3):
                args = [rng.randrange(1 << w) for w in p.widths]
                self.assertEqual(_replay(p, args), p.evaluate(args))

    def test_blocks_forward_and_back(self):
        """All block lengths including ragged tails, with invalid suffixes."""
        g = GrowWidths.of(60, 10, 7)
        x, y = [56, 60, 62, 64, 66], [57, 61, 63, 65]
        s = grow_slots(60)
        xv = [int(i < len(x)) for i in range(s)]
        yv = [int(i < len(y)) for i in range(s-1)]
        x.extend([0]*(s-len(x)))
        y.extend([0]*(s-1-len(y)))
        expected = weights(x, y, xv, yv, g.w, g.F)
        for q in range(1, s):
            calls = 0

            def block(i, start, prev):
                nonlocal calls
                for j in range(start, min(start+q, s-1)):
                    calls += 1
                    prev = step_model(prev, x[i], y[j], x[j+(j >= i)], yv[j], g.w, g.F)
                return prev

            registers = [0]*s
            history = []
            for i in range(s):
                bank = [1 << g.F]
                for start in range(0, s-1, q):
                    bank.append(block(i, start, bank[-1]))
                registers[i] ^= bank[-1]*xv[i]
                history.append(bank)
            self.assertEqual(registers, expected)
            for i in reversed(range(s)):
                bank = history.pop()
                registers[i] ^= bank[-1]*xv[i]
                for start in reversed(range(0, s-1, q)):
                    previous = bank.pop()
                    self.assertEqual(previous ^ block(i, start, bank[-1]), 0)
                self.assertEqual(bank, [1 << g.F])
            self.assertFalse(any(registers))
            self.assertEqual(calls, 2*s*(s-1))

    def test_archive_and_space(self):
        rows = read(DATA/"qft_phase"/"small.csv")
        old = read(DATA/"qft_optimized"/"base.csv")
        self.assertEqual(list(rows), [10, 20, 50, 100, 1000, 10000, 100000])
        for n, values in rows.items():
            r = {k: int(v) for k, v in values.items()}
            self.assertLess(r["retained"], r["blocked"])
            self.assertLess(r["blocked"], r["original_grow"])
            self.assertLess(r["original_grow"], r["prior_rows"])
            self.assertLess(r["block_wires"], r["compressed_wires"])
            self.assertLess(r["compressed_wires"], r["full_wires"])
            if n in old:
                g = int(old[n]["grow_bits"])
                q, wires, saved, compressed = tapes(n, g)
                self.assertEqual((q, wires, saved, compressed),
                                 (r["block_size"], r["block_wires"],
                                  r["original_grow"]-r["blocked"], r["compressed_wires"]))
                # Independent, ungrouped per-level count.
                step = oracles(GrowWidths.of(n, g, (2*n).bit_length()))[0]
                p = compile_program(step.kind, step.w, step.b)
                count = sum(grow_slots(m)*(grow_slots(m)-1) for m in range(2, n+1))
                self.assertEqual(saved, 2*count*p.counts["and"])
