"""Qualtran tests for the paper's recursion. Run in the RRZ v1.0.0 environment."""
import importlib.util
import unittest

if importlib.util.find_spec("qualtran") is None:
    raise unittest.SkipTest("run with Qualtran 0.7.0")

from qualtran.resource_counting import GateCounts, QECGatesCost, get_cost_value

from experiments.qft_qualtran.paper import ArithmeticAllowance, Join, PaperCall, root_call, route
from experiments.qft_qualtran.paper_arithmetic import MultiplyAdd, Quotient
from experiments.qft_qualtran.paper_benchmark import price
from experiments.qft_qualtran.paper_plan import PROOF_M
from experiments.qft_qualtran.resources import gates, toffoli_class
from test_qft_qualtran import check_decomposition, run


class PaperOracles(unittest.TestCase):
    def test_horner_and_division(self):
        check_decomposition(self, MultiplyAdd(4, 2), 5, 3, 6, 11)
        check_decomposition(self, Quotient(4, 2), 6, 2, 1)
        for r in (1, 2, 4):
            fma = MultiplyAdd(4, r)
            for x in range(16):
                for a in range(1 << r):
                    signed = a-(1 << r) if a >> (r-1) else a
                    expected = (x*signed+9) % 16
                    self.assertEqual(run(fma, x, a, 9, 3), (x, a, 9, 3 ^ expected))
            div = Quotient(4, r)
            for x in range(16):
                for y in range(1, 1 << (5-r)):
                    if x//y < 1 << r:
                        self.assertEqual(run(div, x, y, 1), (x, y, 1 ^ (x//y)))

    def test_join_compression(self):
        for records in (1, 2, 7, 15, 32):
            for w in (1, 7, 11):
                join = Join(records, w)
                expanded = sum((gates(b)*n for b, n in join.operations()), GateCounts())
                self.assertEqual(gates(join), expanded)

    def test_bisected_router(self):
        leaves, calls = route(45, 18, 5, 3)
        self.assertEqual(leaves, 24)
        self.assertEqual(calls, {Join(85, 48): 24, Join(60, 48): 48,
                                 Join(30, 48): 96, Join(15, 48): 192})

    def test_complete_graph(self):
        # Compare a single recursive get_cost_value with postorder evaluation.
        for n, m in [(31, 32), (255, 16), (513, 8), (3*PROOF_M+1, PROOF_M)]:
            root = root_call(n, m)
            graph = gates(root)
            row = price(n, m)
            self.assertEqual(toffoli_class(graph), row["total_class"])
            self.assertEqual(graph.toffoli, row["allowance_class"])
            only_circuits = get_cost_value(root, QECGatesCost(), generalizer=lambda b:
                                           None if isinstance(b, ArithmeticAllowance) else b)
            self.assertEqual(only_circuits.toffoli, 0)
            self.assertEqual(graph, only_circuits+GateCounts(toffoli=graph.toffoli))
            self.assertEqual(sum(isinstance(b, PaperCall) for b, _ in root.operations()),
                             len(root.node[0]))
            self.assertEqual(root.slot_bits, root.bits+(root.slots-1).bit_length())
