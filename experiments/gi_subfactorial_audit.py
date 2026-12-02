"""Reproducibility record for the nonabelian converter and its resource proof.

The bounded matrices validate channel identities, not a fitted asymptotic
runtime. The unbalanced runtime is proved in Section 15 of gi-pgm-note.md.
"""

from __future__ import annotations

import hashlib
import json
from math import factorial
from pathlib import Path
import platform
import subprocess

import numpy as np
import scipy

from gi_nonabelian_quotient import (analytic_dimensions, coordinate_reference,
                                    centralizer_reference)
from gi_polar_quotient import (analyze, child_channel_reference, dense_reference,
                               scalar_audit, tiny_grover_reference)
from gi_quotient_resources import converter_parameters, recurrence_report


def reference_cases():
    return {
        "complete_fourier_cases": [analyze(m, t) for m in (2, 3) for t in range(1, 5)],
        "independent_dense_cases": [dense_reference(m, t) for m in (2, 3) for t in (1, 2)],
        "direct_child_channel_cases": [child_channel_reference(t) for t in (1, 2)],
        "explicit_two_projector_circuit": tiny_grover_reference(),
        "scalar_calibrations": [scalar_audit(mass) for mass in (1, 2, 18, 288, factorial(50) ** 2 // 2, 10 ** 1000)],
        "coordinate_cases": [coordinate_reference(m, t) for m, t in ((2, 3), (3, 2))],
        "centralizer_cases": [centralizer_reference(m) for m in (3, 4)],
    }


def audit_report():
    first, second = reference_cases(), reference_cases()
    root = Path(__file__).resolve().parents[1]
    sources = (
        "experiments/gi_subfactorial_audit.py", "experiments/gi_polar_quotient.py",
        "experiments/gi_nonabelian_quotient.py", "experiments/gi_quotient_resources.py",
        "experiments/gi_pgm_probe.py", "experiments/gi_product_batch_probe.py",
        "experiments/gi_binary_quotient.py", "experiments/alternative_qft_probe.py",
        "tests/test_gi_polar_quotient.py", "tests/test_gi_nonabelian_quotient.py",
        "tests/test_gi_quotient_resources.py",
    )
    return {
        "schema_version": 1,
        "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
        "source_sha256": {p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in sources},
        "two_runs_identical": first == second,
        "numerical_cases_per_run": 25,
        **first,
        "exact_converter_parameters": [converter_parameters(b, error) for b in (2, 3, 10, 50)
                                       for error in (0.1, 1e-6)],
        "stripped_resource_recurrences": [recurrence_report(m) for m in (8, 16, 32, 64, 128, 256, 512, 1024, 10000)],
        "exact_fixed_subset_dimensions": [analytic_dimensions(m, 3) for m in (2, 3, 10, 50)],
        "evidence": {
            "derived_gate_bound": "exp(0.5*m*ln(ln(m))+O(m)) at constant decision error; proof, not empirical fit.",
            "derived_copy_and_qubit_bound": "exp(O(log^3 m)), with polynomial factors absorbed; polynomial qubits not established.",
            "promise": "Supplied mixed coset states over S_m wr Z_2: identity subgroup versus <(s,s^-1,1)>; not arbitrary HSP.",
            "implementation": "Explicit subset-projector and diluted-Grover circuit descriptions, with bounded classical matrix checks. No full large-instance finite-gate decoder compiler.",
            "unresolved": "No exp(O(m)) algorithm. The local converter still costs b! times polynomial factors.",
            "review": "Independent internal algebra/resource/code checks; external theorem review and novelty verification remain outstanding. AI-assisted research.",
        },
        "primary_context": [
            {"url": "https://arxiv.org/pdf/quant-ph/0504067", "scope": "Individual subset projectors and unresolved combined measurement; not the converter claimed here."},
            {"url": "https://doi.org/10.1007/s11128-023-04228-2", "scope": "Known subgroup restriction and central elementary-abelian quotient conversion."},
            {"url": "https://arxiv.org/abs/quant-ph/9605034", "scope": "Amplitude amplification/search context; the explicit calibration and promised-input bound are derived in the note."},
        ],
    }


if __name__ == "__main__":
    print(json.dumps(audit_report(), indent=2, allow_nan=False))
