"""Paper one-column allocation checks under the pinned Qualtran version."""
import importlib.util
import unittest

if importlib.util.find_spec("qualtran") is None:
    raise unittest.SkipTest("requires Qualtran 0.7.0")

from experiments.qft_qualtran.benchmark import qubits
from experiments.qft_qualtran.boundary import ScanStep, SortedCopy
from experiments.qft_qualtran.paper import Join, PaperCall, root_call
from experiments.qft_qualtran.paper_arithmetic import ExpMass
from experiments.qft_qualtran.paper_base_space import estimate, exp_space, join_space


class PaperBaseSpace(unittest.TestCase):
    def test_retained_join(self):
        for records in (4, 5, 7, 8, 9, 40):
            gate = Join(records, 9)
            # Sum primitive ports plus work from the concrete call graph.
            full = sum(n*qubits(op) for op, n in gate.operations()
                       if isinstance(op, (SortedCopy, ScanStep)))
            self.assertEqual(join_space(gate), full)

    def test_exponential_history(self):
        for p in (12, 123, 294):
            gate = ExpMass(p, 8, 64)
            (mul, copies), (div, uses) = gate.operations()
            self.assertEqual((copies, uses), (2*(16*p-1), 2))
            self.assertEqual(exp_space(gate)-max(qubits(mul), qubits(div)),
                             16*p*mul.w+sum(gate.widths.values()))

    def test_one_column(self):
        for n in (100, 10000, 1000000):
            root = root_call(n)
            self.assertFalse(root.node[0])
            self.assertEqual(next(root.local())[1], n*n)
            result = estimate(root)
            stages = ("matching", "moments", "exponential", "launch")
            self.assertEqual(result["qubits"], max(result[s+"_qubits"] for s in stages))
            self.assertEqual(result["peak_stage"], "matching" if n == 1000000 else "exponential")
            operator = PaperCall(root.call, root.m, 10)
            self.assertLessEqual(estimate(operator)["qubits"], result["qubits"])
        with self.assertRaises(ValueError):
            estimate(root_call(512, 256))
