"""Randomized two-projector amplification for the GI coset-state decision test.

This is a mathematical reference, not a compiled finite-gate implementation.
For N=m!, the available candidate stack has B^* B=A/N.  Its input projector
checks known clean ancillas, not a reflection about an unknown coset state.
A randomized Grover schedule gives constant detection on A>=1/4 without
assuming a lower bound on every positive eigenvalue of A.  Independent fresh
blocks then give error epsilon in O(sqrt(N) log(1/epsilon)) stack uses.

The schedule is the standard unknown-amplitude idea of Boyer, Brassard,
Hoyer and Tapp, quant-ph/9605034, specialized to the two-projector block.
It is still factorial in m; it is not a polynomial-time GI algorithm.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import json
from math import ceil, factorial, isqrt, log

import numpy as np

from gi_pgm_probe import hidden_involutions, regular_matrix, tensor_product


def grover_success(x, iterations: int):
    """Good-flag probability on a squared singular value x of B."""
    if not isinstance(iterations, int) or iterations < 0:
        raise ValueError("iterations must be a nonnegative integer")
    values = np.asarray(x, dtype=float)
    if np.any(~np.isfinite(values)) or np.any((values < 0) | (values > 1)):
        raise ValueError("squared singular values must lie in [0,1]")
    return np.sin((2 * iterations + 1) * np.arcsin(np.sqrt(values))) ** 2


def mixed_trial_success(x, length: int):
    """Half raw trial, half uniform j in range(length); no inverse gap input."""
    if not isinstance(length, int) or length < 1:
        raise ValueError("length must be a positive integer")
    # Direct averaging is intentional: this is a small reference, not the
    # efficient implementation, which samples one integer j classically.
    raw = grover_success(x, 0)
    averaged = sum(grover_success(x, j) for j in range(length)) / length
    return (raw + averaged) / 2


def decision_parameters(m: int, error: float = 0.1) -> dict:
    if not isinstance(m, int) or isinstance(m, bool) or m < 1:
        raise ValueError("m must be a positive integer")
    if not np.isfinite(error) or not 0 < error < 0.5:
        raise ValueError("error must be between 0 and 1/2")
    n = factorial(m)
    rounds = ceil((32 / 3) * -log(error))
    length = isqrt(4 * n)
    if length * length < 4 * n:
        length += 1
    required_q = ceil(Fraction(rounds * n, 1) / Fraction(str(error)))
    copies = (required_q - 1).bit_length()
    return {
        "m": m,
        "candidate_count": n,
        "target_error_per_hypothesis": error,
        "fresh_blocks": rounds,
        "copies_per_block": copies,
        "total_coset_states": copies * rounds,
        "random_schedule_length": length,
        "max_stack_unitary_calls": rounds * (2 * length - 1),
        "nontrivial_trial_acceptance_lower_bound": 3 / 32,
        "false_negative_upper_bound": (1 - 3 / 32) ** rounds,
        "false_positive_upper_bound": float(Fraction(rounds * n, 2 ** copies)),
        "interpretation": "Ideal primitive-call bound; not a finite-gate compiler or a practical resource estimate.",
    }


def dense_trial_reference(m: int, copies: int, *, max_dimension: int = 512) -> dict:
    """Evaluate the actual mixed-state decision statistics, without sampling."""
    if not isinstance(copies, int) or copies < 1:
        raise ValueError("copies must be positive")
    parameters = decision_parameters(m)
    n = factorial(m)
    g = 2 * n * n
    dimension = g ** copies
    if dimension > max_dimension:
        raise ValueError("dense reference exceeds dimension guard")
    projectors = [tensor_product([(np.eye(g) + regular_matrix(m, h)) / 2] * copies)
                  for h in hidden_involutions(m)]
    frame = sum(projectors)
    values = np.linalg.eigvalsh(frame)
    values = np.clip(values, 0, n)
    values[values < 1e-10] = 0  # Explicit numerical support tolerance.
    response = mixed_trial_success(values / n, parameters["random_schedule_length"])
    return {
        "m": m,
        "copies": copies,
        "dimension": dimension,
        "length": parameters["random_schedule_length"],
        "null_trial_acceptance": float(np.mean(response)),
        "nontrivial_trial_acceptance": float(np.sum(values * response) * 2 ** copies / (n * dimension)),
        "support_fraction": float(np.count_nonzero(values) / dimension),
        "hidden_low_spectral_weight": float(np.sum(values[values < 0.25]) * 2 ** copies / (n * dimension)),
        "spectral_zero_tolerance": 1e-10,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", nargs="+", type=int, default=[3, 5, 10, 20])
    parser.add_argument("--error", type=float, default=0.1)
    args = parser.parse_args()
    print(json.dumps({"experiment": "gi_decision_randomized_amplification",
                      "parameters": [decision_parameters(m, args.error) for m in args.m]},
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
