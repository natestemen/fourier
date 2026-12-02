"""Reproduce the bounded checks accompanying Section 16 of gi-pgm-note.md.

This records reference calculations, not an efficient quantum compiler.
All mathematical claims and restricted lower-bound scopes are in the note.
Run with single-thread BLAS for stable, inexpensive small-matrix checks.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
from math import factorial
from pathlib import Path

from gi_converter_barrier import (
    analyze, dense_reference, degree_lower_bound, parity_game_reference,
    signed_walsh_reference,
)
from gi_decision_search import reference_cases as search_cases, weak_copy_bound
from gi_split_optimization import optimization_report


ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATHS = (
    "experiments/gi_converter_progress_audit.py",
    "experiments/gi_converter_barrier.py",
    "experiments/gi_decision_search.py",
    "experiments/gi_split_optimization.py",
    "experiments/gi_quotient_resources.py",
    "experiments/gi_polar_quotient.py",
    "experiments/gi_nonabelian_quotient.py",
    "experiments/gi_product_batch_probe.py",
    "experiments/gi_pgm_probe.py",
    "experiments/gi_binary_quotient.py",
    "experiments/alternative_qft_probe.py",
    "tests/test_gi_converter_barrier.py",
    "tests/test_gi_decision_search.py",
    "tests/test_gi_split_optimization.py",
)


def numerical_cases() -> dict:
    asymmetric = [0.05, 0.15, 0.8]
    return {
        "weighted_fourier": [
            analyze(2, 1),
            analyze(2, 3, [0.1, 0.2, 0, 0.3, 0, 0, 0.4]),
            analyze(3, 2),
            analyze(3, 2, asymmetric),
            analyze(3, 2, [1, 0, 0]),
            analyze(3, 3, [0.1, 0.2, 0, 0.3, 0, 0, 0.4]),
        ],
        "independent_dense": [
            dense_reference(2, 3, [0.1, 0.2, 0, 0.3, 0, 0, 0.4]),
            dense_reference(3, 1),
            dense_reference(3, 2, asymmetric),
        ],
        "signed_walsh": [signed_walsh_reference(2), signed_walsh_reference(3)],
        "unknown_sign_parity_game": [
            parity_game_reference(m, copies, instrument)
            for m in (2, 3) for copies in (1, 2)
            for instrument in ("known_candidate", "basis_adaptive", "weighted_cancellation")
        ],
        "state_search_and_untwisting": search_cases(),
    }


def audit_report(*, tests_passed: int | None = None) -> dict:
    first, second = numerical_cases(), numerical_cases()
    if first != second:
        raise ArithmeticError("repeat numerical audit changed")
    record = {
        "client_date": "2026-12-02",
        "baseline_commit": "9e58297",
        "status": "AI-assisted derivations with independent internal checks; not external peer review or a novelty certificate.",
        "main_result": "exp(0.5*m*(ln ln m-ln ln ln m)+O(m)) constant-error gates on the supplied order-two S_m-wreath promise",
        "sample_and_retained_qubit_bound": "exp(O(log^3(m)))",
        "local_converter_status": "b! cost not reduced; exp(O(m)) total target remains open",
        "lower_bound_scopes": [
            "Fixed weighted cancellation stack, bounded odd-polynomial response, and failure-to-null output only.",
            "Stripped square-root-binomial/factorial-converter recurrence only.",
            "Weak A marginals after B correlations have been discarded only.",
        ],
        "reference_scope": "Bounded dense/Fourier matrices, ideal membership-search reduction, and stripped resource counts; no large-instance decoder compiled.",
        "repeat_identical": True,
        "numerical": first,
        "exact_degree_bounds": [
            degree_lower_bound(mass, Fraction(1, 10))
            for mass in (2, 18, 288, factorial(100) ** 2 // 2, 10 ** 1000)
        ],
        "exact_weak_copy_bounds": [
            weak_copy_bound(order, Fraction(1, 10))
            for order in (2, 6, factorial(100), 2 ** 500)
        ],
        "split_resources": [
            optimization_report(m, dp_limit=512)
            for m in (64, 128, 256, 512, 1024, 10000)
        ],
        "source_sha256": {
            path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
            for path in SOURCE_PATHS
        },
    }
    if tests_passed is not None:
        if isinstance(tests_passed, bool) or not isinstance(tests_passed, int) or tests_passed < 1:
            raise ValueError("tests_passed must be a positive integer")
        record["full_pytest_passed"] = tests_passed
        record["test_provenance"] = "Observed full-suite count supplied by the caller; this script does not invoke pytest."
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tests-passed", type=int)
    args = parser.parse_args()
    print(json.dumps(audit_report(tests_passed=args.tests_passed), indent=2, allow_nan=False))
