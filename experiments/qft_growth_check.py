"""Audit the analytical child Grow prices using the RRZ environment.

Check each distinct word size used in the saved grid layouts and direct
root. Cost the weight step, tail addition, and angle evaluation separately.
"""
import csv

from snqft.grow import GrowWidths, oracles
from snqft.reversible import program_stats

from .qft_grid import DATA, EPS, _growth, _schedule, allowance, child


def widths():
    selected = set()
    for name in ("fixed.csv", "grid.csv"):
        with (DATA/name).open(newline="") as stream:
            for row in csv.DictReader(stream):
                n, m = int(row["n"]), int(row["chunks"])
                selected.add((n, child(n, 6*EPS/16).bits))
                g, c = _schedule(n, m, EPS)
                for v in (g.width, *g.band_caps):
                    if v > 1:
                        b = child(v, EPS*allowance(v)/(8*c.child_steps)).bits
                        selected.add((v, b))
    return sorted(selected)


def audit():
    largest = [0., 0., 0.]
    sizes = widths()
    for v, b in sizes:
        w = (2*v).bit_length()
        word, step, angle = _growth(w, v, b)
        g = GrowWidths.of(v, b, w)
        assert word == g.word
        for j, (oracle, budget) in enumerate(zip(oracles(g), (step, word, angle), strict=True)):
            stats, _ = program_stats(oracle.kind, oracle.w, oracle.b)
            assert stats["and_compute"] == stats["and_uncompute"] <= budget, (v, b, j, stats, budget)
            assert stats["cnot"] + 4*stats["and_compute"] + 2*word <= 64*budget
            largest[j] = max(largest[j], stats["and_compute"]/budget)
    print(f"Checked {len(sizes)} (capacity, precision) pairs. Largest fractions {largest}")


if __name__ == "__main__":
    audit()
