"""Exact normalization checks for balanced shared-flip decoder interfaces.

These are bounded dense references and exact resource arithmetic, not a
general balanced decoder. Canonical child syndrome POVMs compose to the
original normalized global frame. A quotient converter must consume enough
copies to retain information about a discarded noncommuting factor.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
from itertools import product
import json
from math import factorial, prod
from pathlib import Path
import platform
import subprocess

import numpy as np
import scipy

from gi_pgm_probe import hidden_involutions, tensor_product, wreath_irreps
from gi_product_batch_probe import FLIP, LocalFrames, copy_indices, pair_involution


def _positive(value, name):
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def syndrome_statistics(candidate_count: int, copies: int) -> dict:
    """Exact full-regular-space law; not the conditional law of each irrep."""
    _positive(candidate_count, "candidate_count")
    _positive(copies, "copies")
    q, n = 2 ** copies, candidate_count
    p_zero = Fraction(n + q - 1, n * q)
    p_other = Fraction(n - 1, n * q)
    return {
        "candidate_count": n, "copies": copies, "syndromes": q,
        "hidden_zero_probability": str(p_zero),
        "hidden_each_nonzero_probability": str(p_other),
        "null_each_probability": str(Fraction(1, q)),
        "total_variation": str(Fraction(q - 1, n * q)),
        "classical_sample_scale": str(Fraction(n) + Fraction(n * n, q)),
        "sample_scale_scope": "Theta at constant error for N>=2, q>=2; independent syndrome outputs only, not arbitrary measurements.",
    }


def _phases(degrees, mask):
    phases = np.ones(1)
    for i, d in enumerate(degrees):
        phases = np.kron(phases, np.r_[np.ones(d), np.full(d, -1 if mask >> i & 1 else 1)])
    return phases


def syndrome_composition_reference(m_a: int, m_b: int, labels_a=(0,), labels_b=(0,),
                                   *, max_dimension=512, max_syndromes=16) -> dict:
    """Compare retained-XOR child POVM with directly built global operators."""
    _positive(max_dimension, "max_dimension")
    _positive(max_syndromes, "max_syndromes")
    if not labels_a or len(labels_a) != len(labels_b):
        raise ValueError("label lists must have equal positive length")
    q = 2 ** len(labels_a)
    if q > max_syndromes:
        raise ValueError("syndrome count exceeds guard")
    fa, fb = LocalFrames(m_a, max_dimension), LocalFrames(m_b, max_dimension)
    a, b = fa.get(labels_a), fb.get(labels_b)
    da, db = a["degrees"], b["degrees"]
    dimension = prod(2 * x * y for x, y in zip(da, db))
    if dimension > max_dimension:
        raise ValueError("shared-flip block exceeds dimension guard")
    ia, ib = copy_indices(da, db)
    ea, eb = [], []
    for mask in range(q):
        pa, pb = _phases(da, mask), _phases(db, mask)
        ea.append(pa[:, None] * a["frame"] * pa[None, :] / fa.n)
        eb.append(pb[:, None] * b["frame"] * pb[None, :] / fb.n)
    frame = sum(tensor_product(
        (np.eye(2 * x * y) + np.kron(FLIP, np.kron(fa.local[i][s], fb.local[j][u]))) / 2
        for i, j, x, y in zip(labels_a, labels_b, da, db))
        for s, u in product(range(fa.n), range(fb.n)))
    errors, total = [], np.zeros((dimension, dimension))
    for y in range(q):
        combined = sum(ea[x][ia[:, None], ia[None, :]] *
                       eb[x ^ y][ib[:, None], ib[None, :]] for x in range(q))
        phase = _phases(tuple(x * z for x, z in zip(da, db)), y)
        direct = phase[:, None] * frame * phase[None, :] / (fa.n * fb.n)
        errors.append(float(np.linalg.norm(combined - direct, "fro")))
        total += combined
    return {
        "m_a": m_a, "m_b": m_b, "labels_a": tuple(labels_a), "labels_b": tuple(labels_b),
        "dimension": dimension, "syndromes": q,
        "child_a_normalization_error": float(np.linalg.norm(sum(ea) - np.eye(len(a["frame"])), "fro")),
        "child_b_normalization_error": float(np.linalg.norm(sum(eb) - np.eye(len(b["frame"])), "fro")),
        "max_composition_error": max(errors),
        "global_normalization_error": float(np.linalg.norm(total - np.eye(dimension), "fro")),
    }


def quotient_sample_bound(order_b: int, error=Fraction(0)) -> dict:
    """Necessary input count for one child output, with error in trace distance.

    Both the null output and every hidden output must be within error of their
    respective ideal child states. This is not a sufficient sample bound.
    """
    _positive(order_b, "order_b")
    if isinstance(error, bool):
        raise ValueError("error must lie between zero and one quarter")
    try:
        delta = Fraction(str(error)) if isinstance(error, float) else Fraction(error)
    except (ValueError, TypeError, OverflowError, ZeroDivisionError) as exc:
        raise ValueError("invalid error") from exc
    if not 0 <= delta < Fraction(1, 4):
        raise ValueError("error must lie between zero and one quarter")
    threshold = 1 + order_b * (1 - 4 * delta) ** 2
    ceiling = (threshold.numerator + threshold.denominator - 1) // threshold.denominator
    return {
        "discarded_factor_order": order_b, "trace_distance_error": str(delta),
        "required_two_to_input_copies": str(threshold),
        "minimum_input_copies_lower_bound": (ceiling - 1).bit_length(),
        "scope": "Necessary for a state-only quotient converter; no gate lower bound or construction.",
    }


def support_syndrome_reference() -> dict:
    """A noncommuting witness, not a full-space acceptance statistic."""
    irrep = wreath_irreps(3)[0]
    frame = sum(tensor_product([(np.eye(irrep.degree) + irrep.matrix(h)) / 2] * 3)
                for h in hidden_involutions(3))
    values, vectors = np.linalg.eigh(frame)
    positive = values > 1e-10
    support = vectors[:, positive] @ vectors[:, positive].T
    projectors = []
    for mask in range(8):
        phase = _phases((2, 2, 2), mask)
        projectors.append(phase[:, None] * support * phase[None, :])
    total = sum(projectors)
    commutator = projectors[0] @ projectors[1] - projectors[1] @ projectors[0]
    expected = np.repeat([8 / 3, 32 / 9, 4, 16 / 3, 8], [4, 12, 2, 44, 2])
    eigenvalues = np.linalg.eigvalsh(total)
    return {
        "m": 3, "copies": 3, "wreath_labels": [0, 0, 0], "dimension": len(total),
        "each_support_rank": int(np.count_nonzero(positive)),
        "sum_spectrum_error": float(np.max(np.abs(eigenvalues - expected))),
        "sum_min_eigenvalue": float(eigenvalues[0]),
        "sum_max_eigenvalue": float(eigenvalues[-1]),
        "commutator_operator_norm": float(np.linalg.norm(commutator, 2)),
        "scope": "One fully specified Fourier block; no claim about all normalized support instruments.",
    }


def quotient_mixture_reference(m_a: int, m_b: int, copies: int, *, max_dimension=512) -> dict:
    """Full regular space; average the SAME unknown B parameter over all copies."""
    for value, name in ((m_a, "m_a"), (m_b, "m_b"), (copies, "copies"),
                        (max_dimension, "max_dimension")):
        _positive(value, name)
    na, nb = factorial(m_a), factorial(m_b)
    local_dimension = 2 * na ** 2 * nb ** 2
    dimension = local_dimension ** copies
    if dimension > max_dimension:
        raise ValueError("regular tensor space exceeds dimension guard")
    ua = pair_involution(m_a, hidden_involutions(m_a)[0][0])
    candidates = []
    for h in hidden_involutions(m_b):
        ub = pair_involution(m_b, h[0])
        rho = (np.eye(local_dimension) + np.kron(FLIP, np.kron(ua, ub))) / local_dimension
        candidates.append(tensor_product([rho] * copies))
    mixture = sum(candidates) / nb
    null = np.eye(dimension) / dimension
    q = 2 ** copies
    chi_squared = dimension * float(np.sum(mixture * mixture.T)) - 1
    trace_distance = float(np.sum(np.abs(np.linalg.eigvalsh(mixture - null))) / 2)
    # Independently verify the complete canonical syndrome distribution.
    full_frame = sum(tensor_product([
        (np.eye(local_dimension) + np.kron(FLIP, np.kron(
            pair_involution(m_a, ha[0]), pair_involution(m_b, hb[0])))) / 2] * copies)
        for ha in hidden_involutions(m_a) for hb in hidden_involutions(m_b))
    actual = candidates[0]
    syndrome_errors, null_errors = [], []
    for mask in range(q):
        phase = _phases((na ** 2 * nb ** 2,) * copies, mask)
        effect = phase[:, None] * full_frame * phase[None, :] / (na * nb)
        probability = float(np.sum(actual * effect.T))
        expected = (1 / (na * nb) if mask == 0 else 0) + (1 - 1 / (na * nb)) / q
        syndrome_errors.append(abs(probability - expected))
        null_errors.append(abs(float(np.trace(effect)) / dimension - 1 / q))
    return {
        "m_a": m_a, "m_b": m_b, "copies": copies, "dimension": dimension,
        "discarded_factor_order": nb, "chi_squared": chi_squared,
        "chi_squared_formula": (q - 1) / nb,
        "chi_squared_error": abs(chi_squared - (q - 1) / nb),
        "trace_distance": trace_distance,
        "trace_distance_bound": min(1.0, np.sqrt((q - 1) / nb) / 2),
        "syndrome_law_error": max(syndrome_errors), "null_syndrome_error": max(null_errors),
        "mixture_trace_error": abs(float(np.trace(mixture)) - 1),
    }


def reference_cases():
    return {
        "syndrome_blocks": [syndrome_composition_reference(a, b, la, lb) for a, b, la, lb in
                            ((2, 2, (0,), (0,)), (2, 2, (0, 0), (0, 0)),
                             (3, 2, (0,), (0,)), (3, 2, (0, 0), (0, 0)),
                             (3, 3, (0,), (0,)))],
        "regular_mixtures": [quotient_mixture_reference(a, b, t) for a, b, t in
                             ((1, 2, 1), (1, 2, 2), (1, 2, 3), (2, 2, 1), (1, 3, 1))],
        "support_syndrome_witness": support_syndrome_reference(),
    }


def audit_report():
    from gi_binary_quotient import analyze

    def run():
        return {**reference_cases(), "binary_quotient_cases": [
            analyze(m, bits) for m, bits in ((1, 0), (2, 1), (2, 2), (3, 1), (3, 2))]}

    first, second = run(), run()
    root = Path(__file__).resolve().parents[1]
    sources = (
        "experiments/gi_joint_decoder_audit.py", "experiments/gi_binary_quotient.py",
        "experiments/gi_product_batch_probe.py", "experiments/gi_pgm_probe.py",
        "experiments/alternative_qft_probe.py", "tests/test_gi_joint_decoder_audit.py",
        "tests/test_gi_binary_quotient.py",
    )
    return {
        "schema_version": 1,
        "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
        "source_sha256": {path: hashlib.sha256((root / path).read_bytes()).hexdigest() for path in sources},
        "two_runs_identical": first == second,
        "numerical_cases": 16,
        "binary_conditional_branches": sum(case["checked_conditional_branches"] for case in first["binary_quotient_cases"]),
        "exact_parameter_examples": {
            "quotient_sample_bounds": [quotient_sample_bound(factorial(m), error)
                                       for m in (2, 10, 25, 50) for error in (Fraction(0), Fraction(1, 32))],
            "syndrome_statistics": [syndrome_statistics(factorial(m), factorial(m).bit_length() + 8)
                                    for m in (4, 10, 25, 50)],
        },
        **first,
        "evidence": {
            "proved_in_note": "Explicit binary quotient specialization; optimal exact copy count; canonical syndrome composition; conditional exp(O(m)) recurrence.",
            "not_proved": "No exp(O(m)) decoder or quotient converter for balanced general symmetric-group factors; no improved unconditional S_n runtime.",
            "implementation": "Guarded classical matrix references and exact arithmetic, not a complete finite-gate quantum compiler.",
            "review": "AI-assisted research with independent internal checks, not external peer review or novelty certification. Main QFT manuscript unchanged.",
        },
        "primary_source": {
            "url": "https://doi.org/10.1007/s11128-023-04228-2",
            "scope": "Section 2.4 subgroup restriction; Lemma 2 central elementary-abelian quotient conversion. Binary construction is an explicit specialization.",
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--candidate-count", type=int)
    parser.add_argument("--copies", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(audit_report() if args.audit else syndrome_statistics(args.candidate_count, args.copies)
                     if args.candidate_count is not None else reference_cases(), indent=2, allow_nan=False))
