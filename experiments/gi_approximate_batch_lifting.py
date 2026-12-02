"""Conditional lifting of a state-only subgroup decoder to a coherent batch test.

This does not supply a faster subgroup decoder or improve the current runtime.
It verifies the interface for using general acceptance effects (not necessarily
projectors), with explicit completeness, soundness, and coherent amplification.
See gi-pgm-note.md Section 13 for the proof and remaining product-group problem.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
from math import ceil, comb, isqrt, lgamma, log, sqrt
from pathlib import Path
import platform
import subprocess

import numpy as np
import scipy

from gi_decision_amplification import grover_success, mixed_trial_success


def lifting_parameters(batches: int, error: float = 0.1) -> dict:
    if not isinstance(batches, int) or isinstance(batches, bool) or batches < 1:
        raise ValueError("batches must be a positive integer")
    if not np.isfinite(error) or not 0 < error < 0.5:
        raise ValueError("error must lie between zero and one half")
    rounds = ceil((32 / 3) * -log(error))
    length = isqrt(16 * batches)
    if length * length < 16 * batches:
        length += 1
    eta = Fraction(str(error)) / (81 * rounds * batches)
    return {
        "batches": batches, "target_error": error,
        "fresh_blocks": rounds, "schedule_length": length,
        "max_dilation_calls": rounds * (2 * length - 1),
        "required_completeness_error": 1 / 16,
        "required_null_acceptance_exact": str(eta),
        "required_null_acceptance_bits": log(eta.denominator, 2) - log(eta.numerator, 2),
        "low_spectral_weight_bound": 1 / 4,
        "hidden_trial_acceptance_bound": 3 / 32,
        "false_negative_bound": (29 / 32) ** rounds,
        "false_positive_bound": float(rounds * (2 * length - 1) ** 2 * eta),
        "scope": "Conditional on a state-only decoder with a coherent dilation; its gate, sample and workspace costs are not included.",
    }


def _hermitian(matrix: np.ndarray, name: str) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=complex)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not matrix.shape[0]:
        raise ValueError(f"{name} must be a nonempty square matrix")
    if not np.all(np.isfinite(matrix)) or not np.allclose(matrix, matrix.conj().T, atol=1e-12, rtol=0):
        raise ValueError(f"{name} must be finite and Hermitian")
    return matrix


def effect_dilation(effect: np.ndarray) -> np.ndarray:
    """Explicit unitary with success-flag effect E; only a dense verifier."""
    effect = _hermitian(effect, "effect")
    values, vectors = np.linalg.eigh(effect)
    if values[0] < -1e-12 or values[-1] > 1 + 1e-12:
        raise ValueError("effect must lie between zero and identity")
    values = np.clip(values, 0, 1)
    good = (vectors * np.sqrt(values)) @ vectors.conj().T
    bad = (vectors * np.sqrt(1 - values)) @ vectors.conj().T
    return np.block([[bad, -good], [good, bad]])


def analyze_effects(effects: list[np.ndarray], state: np.ndarray, correct_batch: int = 0,
                    *, threshold: float = 1 / 16, max_dimension: int = 256) -> dict:
    if not effects or not 0 <= correct_batch < len(effects):
        raise ValueError("a valid correct batch is required")
    state = _hermitian(state, "state")
    if not np.isclose(np.trace(state), 1, atol=1e-12, rtol=0) or np.linalg.eigvalsh(state)[0] < -1e-12:
        raise ValueError("state must be a density matrix")
    if not 0 < threshold < 1:
        raise ValueError("threshold must lie between zero and one")
    d, count = len(state), len(effects)
    if 2 * count * d > max_dimension:
        raise ValueError("dilation exceeds dimension guard")
    effects = [_hermitian(e, "effect") for e in effects]
    if any(e.shape != state.shape for e in effects):
        raise ValueError("effect dimensions differ from state")
    blocks = [effect_dilation(e) for e in effects]
    average = sum(effects) / count
    values, vectors = np.linalg.eigh(average)
    values = np.clip(values, 0, 1)
    delta = max(0.0, float(1 - np.trace(state @ effects[correct_batch]).real))
    low = vectors[:, values < threshold / count]
    low_weight = float(np.trace(low.conj().T @ state @ low).real)
    low_bound = min(1.0, (sqrt(threshold) + sqrt(delta)) ** 2)
    size = 2 * count * d
    selected = np.zeros((size, size), complex)
    source = np.zeros((size, d), complex)
    success = np.zeros((size, size), complex)
    for i, block in enumerate(blocks):
        start = 2 * i * d
        selected[start:start + 2 * d, start:start + 2 * d] = block
        source[start:start + d] = np.eye(d) / sqrt(count)
        success[start + d:start + 2 * d, start + d:start + 2 * d] = np.eye(d)
    source_reflection = 2 * source @ source.conj().T - np.eye(size)
    success_reflection = 2 * success - np.eye(size)
    iterate = -selected @ source_reflection @ selected.conj().T @ success_reflection
    columns = selected @ source
    errors = []
    for j in range(5):
        actual = columns.conj().T @ success @ columns
        expected = (vectors * grover_success(values, j)) @ vectors.conj().T
        errors.append(float(np.linalg.norm(actual - expected)))
        columns = iterate @ columns
    length = lifting_parameters(count)["schedule_length"]
    response = mixed_trial_success(values, length)
    trial = (vectors * response) @ vectors.conj().T
    null_mean = float(np.trace(average).real / d)
    return {
        "batches": count, "data_dimension": d,
        "completeness_error": delta, "low_weight": low_weight, "low_weight_bound": low_bound,
        "hidden_trial_acceptance": float(np.trace(state @ trial).real),
        "null_trial_acceptance": float(np.mean(response)),
        "null_amplification_bound": min(1.0, (2 * length - 1) ** 2 * null_mean),
        "dilation_unitarity_error": float(np.linalg.norm(selected @ selected.conj().T - np.eye(size))),
        "raw_effect_error": errors[0], "max_amplification_effect_error": max(errors),
        "warning": "Generic-effect verification only; no new subgroup decoder is supplied.",
    }


def audit_report() -> dict:
    from gi_product_batch_probe import analyze, analyze_block, dense_reference, subgroup_restriction_reference

    def cases():
        generic = []
        for seed in range(8):
            rng = np.random.default_rng(seed)
            u, _ = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
            state = (u * [0.4, 0.6, 0, 0]) @ u.conj().T
            e = (u * [0.99, 0.98, 0.1, 0]) @ u.conj().T
            v, _ = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
            generic.append(analyze_effects([e, (v * [0.1, 0.05, 0.02, 0]) @ v.conj().T], state))
        return {
            "product_compressions": [analyze(a, b, t) for a, b, t in
                                     [(1, 2, 1), (2, 2, 1), (2, 2, 2), (2, 2, 3), (3, 2, 1), (3, 2, 2)]],
            "independent_regular_checks": [dense_reference(a, b, 1) for a, b in [(1, 2), (2, 2), (3, 2)]],
            "noncommuting_witness": analyze_block(3, 2, (0, 0), (0, 0)),
            "subgroup_restrictions": [subgroup_restriction_reference(m, h) for m, h in
                                      [(1, 1), (2, 1), (2, 2), (3, 2)]],
            "generic_effect_dilations": generic,
        }

    first, second = cases(), cases()
    identical = json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
    if not identical:
        raise ArithmeticError("numerical cases did not reproduce identically")
    roots = Path(__file__).resolve().parents[1]
    sources = ["experiments/gi_approximate_batch_lifting.py", "experiments/gi_product_batch_probe.py",
               "tests/test_gi_approximate_batch_lifting.py", "tests/test_gi_product_batch_probe.py",
               "experiments/gi_pgm_probe.py", "experiments/gi_decision_amplification.py",
               "experiments/alternative_qft_probe.py"]
    comparisons = []
    for m in (10, 20, 50, 100):
        a, b = m // 2, m - m // 2
        comparisons.append({
            "m": m, "balanced_block_sizes": [a, b],
            "proved_binary_batch_log2_leading_calls": (lgamma(m + 1) / log(2) - m // 2) / 2,
            "conditional_balanced_outer_log2_calls": log(comb(m, a), 2) / 2,
            "conditional_balanced_index": comb(m, a),
            "shared_flip_compression_extra_log2_scale": lgamma(max(a, b) + 1) / (2 * log(2)),
            "solvable_batch_log2_outer_floor": max(0, lgamma(m + 1) / (2 * log(2)) - (m - 1) * log(24, 2) / 6),
            "warning": "Leading scales only. Balanced outer factor omits the UNRESOLVED decoder; compression entry is a restricted asymptotic lower-bound scale, not a precise minimum query count.",
        })
    return {
        "experiment": "nonfactorial_decoder_target_and_access_obstructions",
        "audit_date": "2026-12-02",
        "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=roots, text=True).strip(),
        "reproduction_command": "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/gi_approximate_batch_lifting.py --audit",
        "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                    "scipy": scipy.__version__, "platform": platform.platform()},
        "source_sha256": {p: hashlib.sha256((roots / p).read_bytes()).hexdigest() for p in sources},
        "two_runs_identical": identical,
        "conditional_parameters": [lifting_parameters(l, eps) for l in (1, 6, 252, 184756)
                                   for eps in (0.1, 1e-6)],
        "leading_scale_comparisons": comparisons,
        **first,
        "evidence": {
            "proved_in_note": "Exact subgroup channel; approximate-effect lifting; shared-flip compression's small actual-input acceptance; Section 13.",
            "not_proved": "No exp(O(m)) or polynomial coset-state decoder, no additive product decoder, no uniform growing-base AMR cost bound.",
            "implementation": "Guarded classical dense references and parameter arithmetic only; no missing subgroup decoder or full gate compiler.",
            "scope": "Internal AI-assisted checks, not external peer review or a general HSP lower bound. Existing QFT paper unchanged.",
        },
        "primary_sources": [
            {"url": "https://doi.org/10.1017/S1446788700004353", "verified_scope": "Dixon Theorem 3: solvable permutation subgroup order at most 24^((m-1)/3)."},
            {"url": "https://arxiv.org/pdf/quant-ph/0603251", "verified_scope": "Accessible AMR preprint sections 3.1-3.3; fixed-base matching and dimension-sensitive progress. Published full-text constants not verified."},
            {"url": "https://arxiv.org/abs/1512.03547", "verified_scope": "Babai's quasipolynomial explicit graph/string-isomorphism algorithm, not a supplied-coset-state decoder."},
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--batches", type=int, default=252)
    parser.add_argument("--error", type=float, default=0.1)
    args = parser.parse_args()
    print(json.dumps(audit_report() if args.audit else lifting_parameters(args.batches, args.error),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
