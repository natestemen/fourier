"""Check the analytical allocation against individual Qualtran tapes."""
import csv
import importlib.util
import unittest
from pathlib import Path

if any(importlib.util.find_spec(k) is None for k in ("snqft", "qualtran")):
    raise unittest.SkipTest("requires the pinned RRZ environment")

from experiments.qft_qualtran import wide_space as space
from experiments.qft_qualtran.benchmark import qubits
from experiments.qft_qualtran.hybrid_induction import AxialRead
from experiments.qft_qualtran.lean_grid import LeanGrid, Sweep, endpoints, fixed
from experiments.qft_qualtran.lean_star import LeanStar, choice, histogram


def archive(name):
    folder = Path(__file__).resolve().parents[1]/"data"/"qft_lean"
    with (folder/name).open(newline="") as f:
        return list(csv.DictReader(f))


class WideSpace(unittest.TestCase):
    def test_local_tapes(self):
        for n, k in [(2, 2), (4, 3), (10, 5), (100, 14), (1000, 45)]:
            b = 32
            star = LeanStar(n, k, b)
            layout, frac = star.layout
            e = layout.e
            positive_odd = sum(count for (a, negative), count in histogram(n, k).items()
                               if not negative and choice(a, frac+e, e)[1])
            self.assertEqual(space.star_space(n, k, b), qubits(star)+e*positive_odd)
            self.assertEqual(space._angle_read(n, b), qubits(AxialRead(n, b)))
            gate = next(endpoints(n, 2*k*(layout.d+1)))[0]
            self.assertEqual(space.endpoint_floor(n, k, layout.d), qubits(gate))

    def check_plan(self, outer):
        result = space.estimate(outer)
        stages = ["boundary", "positions", "sweep", "extraction"]
        peak = max(stages, key=lambda name: result[name+"_qubits"])
        self.assertEqual(result["peak_stage"], peak)
        self.assertEqual(result["qubits"], result[peak+"_qubits"])
        self.assertGreater(result["boundary_qubits"],
                           result["resident_qubits"]+8*result["endpoint_floor"])
        for k, value in result.items():
            if k != "peak_stage":
                self.assertIs(type(value), int)
                self.assertGreater(value, 0)
        return result

    def test_previous_audit(self):
        layouts = archive("layouts.csv")
        checked = set()
        for row in archive("audit.csv"):
            n = int(row["n"])
            m = int(row["m"])
            name = row["schedule"]
            plan = next(r for r in layouts if int(r["n"]) == n and int(r["m"]) == m
                        and r["schedule"] == name)
            cap = int(plan["capacity"])
            if name == "fixed":
                sweeps = tuple(fixed(cap, m, int(plan[f"q{i+1}"]), bool(i)) for i in range(2))
            else:
                t = int(plan["ticks1"])
                sweeps = (Sweep(int(plan["q1"]), t, t),)*2
            self.assertEqual(sum(x.cells for x in sweeps), int(plan["cells"]))
            outer = LeanGrid(cap, m, sweeps, int(plan["ordering"]))
            result = self.check_plan(outer)
            self.assertEqual(result["endpoint_floor"], int(row["local_sort_qubits"]))
            checked.add((n, name))
        self.assertTrue({(n, name) for n in (7500, 8192, 9999)
                         for name in ("fixed", "balanced")} <= checked)

    def test_million(self):
        n, m = 1_000_000, 10
        sweeps = tuple(fixed(n, m, 160, second) for second in (False, True))
        result = self.check_plan(LeanGrid(n, m, sweeps))
        self.assertGreater(result["endpoint_floor"], 10**14)
