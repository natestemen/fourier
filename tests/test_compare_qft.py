"""Check the finite QFT comparisons without repeating the million-box search."""
import csv
from fractions import Fraction

import pytest

from experiments import compare_qft as comparison


def read_table(name):
    with (comparison.DATA / f"{name}.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def test_layouts_match_both_tables():
    fields = ("n", "chunks", "block", "moves")
    expected = [(r["series"], *(r[k] for k in fields)) for r in read_table("layouts")]
    actual = [(series, *(r[k] for k in fields))
              for series in ("published", "internal") for r in read_table(series)]
    assert actual == expected
    assert len({(series, n) for series, n, *_ in actual}) == len(actual)


def test_published_subtotals_and_error():
    assert comparison.EPSILONS["published"] * 7/16 == Fraction(1, 1000)
    rows = read_table("published")
    assert [int(r["n"]) for r in rows] == list(comparison.RRZ)
    for row in rows:
        assert Fraction(row["operator_error"]) == Fraction(1, 1000)
        gates, qubits = comparison.RRZ[int(row["n"])]
        assert int(row["rrz_toffoli_class_total"]) == gates
        assert int(row["rrz_total_qubits"]) == qubits
        total = sum(int(v) for k, v in row.items() if k.endswith("_ccx"))
        assert total == int(row["grid_ccx_subtotal"])
        assert total / gates == float(row["grid_ccx_subtotal_over_rrz"])
        assert int(row["grid_table_qubits_only"]) / qubits == float(row["grid_table_qubits_over_rrz"])


def test_internal_ratios_and_error():
    assert comparison.EPSILONS["internal"] == Fraction(1, 10**6)
    for row in read_table("internal"):
        assert Fraction(row["channel_error"]) == Fraction(1, 10**6)
        grid = int(row["one_grid_clifford_t_budget"])
        direct = int(row["direct_clifford_t_budget"])
        rotations = int(row["direct_young_rotation_clifford_t_subtotal"])
        assert 0 < rotations <= direct
        assert grid / direct == float(row["grid_over_direct"])
        assert grid / rotations == float(row["grid_over_direct_rotations"])


@pytest.mark.parametrize("series,sweep", [("published", False), ("internal", True)])
def test_smallest_layout_reproduces_counts(series, sweep):
    layout = next(r for r in read_table("layouts") if r["series"] == series)
    expected = read_table(series)[0]
    actual = comparison.compare(layout, sweep=sweep)
    assert actual.keys() == expected.keys()
    # Exclude totals that depend on the synthesized phase gradient.
    for key in actual:
        if key.endswith("_ccx") or key in (
            "chunks", "moves", "block", "grid_table_qubits_only",
            "direct_young_rotation_clifford_t_subtotal",
        ):
            assert actual[key] == int(expected[key])
