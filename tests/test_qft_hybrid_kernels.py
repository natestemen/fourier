"""Test the finite arithmetic adapter in the pinned Qualtran environment."""
import importlib.util
from math import log2
import unittest

if importlib.util.find_spec("qualtran") is None:
    raise unittest.SkipTest("run with Qualtran 0.7.0")

from experiments.qft_qualtran.hybrid_kernels import FastCauchy, InterlacedLogs, kernel_cost
from experiments.qft_qualtran.resources import gates, toffoli_class
from experiments.qft_walk_tradeoff import error_coefficient
from test_qft_qualtran import check_decomposition, pack, run, unpack


class InterlacedLogTest(unittest.TestCase):
    def test_decompositions(self):
        check_decomposition(self, InterlacedLogs(1, 2, 5), pack([0, 3], 2), 3, 11)
        check_decomposition(self, InterlacedLogs(1, 2, 5, True), pack([0, 3], 2), 3, 3, 11)

    def test_values_clean_and_dirty(self):
        for nodes, flags in [
            ([0, 3, 5, 7], 15),                 # square
            ([4, 3, 5, 7], 14),                 # leading blank for a star
            ([2, 4, 2, 5, 17, 22], 51),         # interior padding
            ([0, 0, 0, 0], 0),                  # idle slot
            ([0, 2, 941, 1023], 15),            # full d-bit gaps
        ]:
            for delete in (False, True):
                if delete and flags == 14:
                    continue
                k, d, bits = len(nodes)//2, max(nodes).bit_length() or 2, 21
                live = [i for i in range(len(nodes)) if flags >> i & 1]
                targets = range(1, 2*k, 2) if delete else range(2*k)
                slot = InterlacedLogs(k, d, bits, delete)
                m = sum(nodes[i]*(1 if i % 2 else -1) for i in live)
                args = [pack(nodes, d), flags] + ([m] if delete else [])
                result = run(slot, *args, 17)
                self.assertEqual(result[:-1], tuple(args))
                self.assertEqual(slot.profile.products, slot.products())
                width = bits+slot.exponent
                outputs = unpack(result[-1] ^ 17, [width]*len(targets))
                for i, raw in zip(targets, outputs, strict=True):
                    if i not in live:
                        self.assertEqual(raw, 0)
                        continue
                    signed = raw-(1 << width) if raw >> (width-1) else raw
                    reference = sum((1 if (i-j) % 2 else -1)*log2(abs(nodes[i]-nodes[j]))
                                    for j in live if i != j)
                    if delete:
                        reference -= log2(m)
                    self.assertLess(abs(signed/2**bits-reference), 2**-bits)

    def test_kernel_prices_match_graph(self):
        for k, d, error_bits in [(1, 3, 12), (2, 3, 13), (3, 4, 28), (7, 8, 24),
                                 (16, 12, 35), (23, 15, 40), (128, 16, 47)]:
            for delete in (False, True):
                kernel = FastCauchy(k, d, error_bits, delete)
                measured = gates(kernel)
                self.assertEqual(measured.t, 0)
                self.assertEqual(kernel_cost(k, d, error_bits, delete), toffoli_class(measured))
                self.assertEqual(sum(fee for _, fee in kernel.allowances()), measured.toffoli)
                if k > 1 and not delete:
                    self.assertLessEqual(error_coefficient(k, d) << error_bits, 1 << kernel.bits)
                if k == 1:
                    self.assertEqual(measured.and_bloq, 0)
