"""Binary affine-fiber image reflections and disjoint-swap candidate batches.

The polynomial circuit is described in gi-pgm-note.md, Section 12: reversible
binary Gaussian elimination, Hadamards, a predicate phase, and uncomputation.
This module is a guarded dense verifier, NOT that circuit's gate compiler.
The group mechanism is known (Roetteler--Beth, quant-ph/9812070); the encoded
image specialization and batching argument are derived in the research note.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
from itertools import permutations, product
import json
from math import factorial, isqrt, sqrt
from pathlib import Path
import platform
import subprocess

import numpy as np
import scipy
from scipy.linalg import hadamard

from gi_decision_amplification import decision_parameters, mixed_trial_success
from gi_pgm_probe import (compose, group_elements, hidden_involutions,
                          regular_matrix, tensor_product)


def _integer(value: int, name: str, minimum: int = 0) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def affine_solution(rows: tuple[int, ...], rhs: tuple[int, ...], width: int):
    """Solve rows*x=rhs over F2. Return (origin, kernel basis, rank), or None.

    Bit-packed rows avoid floating-point rank decisions. This classical
    reference uses data-dependent control; its reversible implementation must
    use bounded scans and retain/uncompute the elimination transcript.
    """
    _integer(width, "width")
    if len(rows) != len(rhs):
        raise ValueError("row and right-hand-side counts differ")
    for row in rows:
        _integer(row, "row")
        if row >= 1 << width:
            raise ValueError("row exceeds declared width")
    if any(x not in (0, 1) for x in rhs):
        raise ValueError("right-hand side must be binary")
    work = [row | (int(bit) << width) for row, bit in zip(rows, rhs)]
    pivots = []
    for column in range(width):
        found = next((i for i in range(len(pivots), len(work))
                      if (work[i] >> column) & 1), None)
        if found is None:
            continue
        at = len(pivots)
        work[at], work[found] = work[found], work[at]
        for i in range(len(work)):
            if i != at and (work[i] >> column) & 1:
                work[i] ^= work[at]
        pivots.append(column)
    mask = (1 << width) - 1
    if any(not (row & mask) and row >> width for row in work):
        return None
    origin = sum(((work[i] >> width) & 1) << p for i, p in enumerate(pivots))
    basis = []
    for free in range(width):
        if free not in pivots:
            vector = 1 << free
            for i, pivot in enumerate(pivots):
                vector |= ((work[i] >> free) & 1) << pivot
            basis.append(vector)
    return origin, tuple(basis), len(pivots)


def fiber_state(rows: tuple[int, ...], rhs: tuple[int, ...], width: int,
                *, max_dimension: int = 1024) -> np.ndarray:
    _integer(width, "width")
    if 1 << width > max_dimension:
        raise ValueError("fiber state exceeds dimension guard")
    solution = affine_solution(rows, rhs, width)
    state = np.zeros(1 << width)
    if solution is None:
        return state
    origin, basis, _ = solution
    for free in range(1 << len(basis)):
        word = origin
        for j, vector in enumerate(basis):
            if (free >> j) & 1:
                word ^= vector
        state[word] = 2 ** (-len(basis) / 2)
    return state


def _xor(values) -> int:
    result = 0
    for value in values:
        result ^= value
    return result


def binary_image_reference(bits: int, copies: int, character: int,
                           *, max_dimension: int = 1024) -> dict:
    """Independently compare the affine-fiber projector with supp(S_E S_E*)."""
    _integer(bits, "bits", 1)
    _integer(copies, "copies", 1)
    _integer(character, "character")
    h, q = 1 << bits, 1 << copies
    if character >= h:
        raise ValueError("character exceeds group dimension")
    domain, ambient = h ** (2 * copies), h ** (2 * copies - 1) * q
    if max(domain, ambient) > max_dimension:
        raise ValueError("binary image exceeds dimension guard")
    data = tuple(product(range(h), repeat=2 * copies - 1))
    lookup = {x: i for i, x in enumerate(data)}
    factor = np.zeros((ambient, domain))
    for column, alpha in enumerate(product(range(h), repeat=2 * copies)):
        for c in range(q):
            active = tuple(alpha[2 * i + ((c >> i) & 1)] for i in range(copies))
            passive = tuple(alpha[2 * i + (1 - ((c >> i) & 1))] for i in range(copies))
            z = active[0]
            key = tuple(x ^ z for x in active[1:]) + passive
            factor[lookup[key] * q + c, column] = (-1) ** ((character & z).bit_count() % 2) / sqrt(q)
    fourier = np.kron(hadamard(len(data)) / sqrt(len(data)), np.eye(q))
    groups = defaultdict(list)
    formula_values = []
    for index, frequencies in enumerate(data):
        active = (character ^ _xor(frequencies[:copies - 1]),) + frequencies[:copies - 1]
        passive = frequencies[copies - 1:]
        for c in range(q):
            p = tuple(passive[i] if (c >> i) & 1 else active[i] for i in range(copies))
            s = tuple(active[i] if (c >> i) & 1 else passive[i] for i in range(copies))
            groups[p + s].append(index * q + c)
    expected = np.zeros((ambient, ambient))
    for labels, positions in groups.items():
        p, s = labels[:copies], labels[copies:]
        target = character ^ _xor(p)
        rows = tuple(sum((((p[i] ^ s[i]) >> bit) & 1) << i for i in range(copies))
                     for bit in range(bits))
        rhs = tuple((target >> bit) & 1 for bit in range(bits))
        state = fiber_state(rows, rhs, copies, max_dimension=max_dimension)
        assert sorted(position % q for position in positions) == np.flatnonzero(state).tolist()
        expected[np.ix_(positions, positions)] = 1 / len(positions)
        formula_values.append(h * len(positions) / q)
    gram = factor.T @ factor
    values, vectors = np.linalg.eigh(factor @ factor.T)
    basis = vectors[:, values > 1e-10]
    actual = fourier @ (basis @ basis.T) @ fourier.T
    reflection = np.eye(ambient) - 2 * expected
    return {
        "bits": bits, "copies": copies, "character": character,
        "domain_dimension": domain, "output_dimension": ambient,
        "image_rank": len(groups), "rank_from_spectrum": int(np.sum(values > 1e-10)),
        "fiber_projector_error": float(np.linalg.norm(actual - expected)),
        "reflection_square_error": float(np.linalg.norm(reflection @ reflection - np.eye(ambient))),
        "positive_spectrum_error": float(np.max(np.abs(
            np.sort(values[values > 1e-10]) - np.sort(formula_values)))),
        "smallest_positive_eigenvalue": float(min(formula_values)),
        "gram_defect": float(np.sum((gram - np.eye(domain)) ** 2) / domain),
        "gram_defect_formula": (h - 1) / q,
        "warning": "Dense verifier; affine-fiber circuit specified analytically, not compiled here.",
    }


def swap_coset(permutation: tuple[int, ...]) -> tuple[tuple[int, ...], int]:
    """p=representative*e, E generated by (12),(34),... ."""
    m = len(permutation)
    if tuple(sorted(permutation)) != tuple(range(1, m + 1)) or m < 1:
        raise ValueError("invalid permutation")
    representative = list(permutation)
    word = 0
    for i in range(m // 2):
        a, b = 2 * i, 2 * i + 1
        if representative[a] > representative[b]:
            representative[a], representative[b] = representative[b], representative[a]
            word |= 1 << i
    return tuple(representative), word


def batch_parameters(m: int, error: float = 0.1) -> dict:
    result = decision_parameters(m, error)
    h = 1 << (m // 2)
    index = factorial(m) // h
    length = isqrt(4 * index)
    if length * length < 4 * index:
        length += 1
    result.update({
        "subgroup_order": h, "candidate_batches": index,
        "random_schedule_length": length,
        "max_stack_unitary_calls": result["fresh_blocks"] * (2 * length - 1),
        "ideal_leading_call_reduction": sqrt(h),
        "interpretation": "Polynomial-cost batch primitives, not single-candidate calls; still factorial-time overall.",
    })
    return result


def batch_reference(m: int, copies: int, *, max_dimension: int = 512) -> dict:
    """Build batch projectors two independent ways, then audit their sum F."""
    _integer(m, "m", 1)
    _integer(copies, "copies", 1)
    n, h, q = factorial(m), 1 << (m // 2), 1 << copies
    local_size = 2 * n * n
    ambient = local_size ** copies
    if ambient > max_dimension:
        raise ValueError("batch reference exceeds dimension guard")
    group = tuple(permutations(range(1, m + 1)))
    identity = tuple(range(1, m + 1))
    representatives = tuple(sorted({swap_coset(s)[0] for s in group}))
    small = tuple(s for s in group if swap_coset(s)[0] == identity)
    candidates = {s: tensor_product([(np.eye(local_size) + regular_matrix(m, x)) / 2] * copies)
                  for s, x in zip(group, hidden_involutions(m))}
    elements = group_elements(m)
    labels = tuple((a, b, p, v, z) for a, b, p, v, z in
                   product(representatives, representatives, range(h), range(h), (0, 1)))
    transform = np.zeros((local_size, local_size))
    for column, (a, b, c) in enumerate(elements):
        ca, wa = swap_coset(a)
        cb, wb = swap_coset(b)
        for row, (ra, rb, p, v, z) in enumerate(labels):
            if ca == ra and cb == rb:
                parity = (p & wa).bit_count() + (v & wb).bit_count() + z * c
                transform[row, column] = (-1) ** parity / sqrt(2 * h * h)
    full_transform = tensor_product([transform] * copies)
    valid = []
    for coordinates in product(labels, repeat=copies):
        rows = tuple(x[2] ^ x[3] for x in coordinates)
        rhs = tuple(x[4] for x in coordinates)
        valid.append(affine_solution(rows, rhs, m // 2) is not None)
    binary_projector = (full_transform.T * valid) @ full_transform
    small_frame = sum(candidates[s] for s in small)
    val, vec = np.linalg.eigh(small_frame)
    support = vec[:, val > 1e-10]
    seed = support @ support.T
    batch_frame = np.zeros((ambient, ambient))
    max_conjugacy_error = 0.0
    for g in representatives:
        action = tensor_product([regular_matrix(m, (g, identity, 0))] * copies)
        batch = action @ binary_projector @ action.T
        local_frame = sum(candidates[compose(g, e)] for e in small)
        ev, vv = np.linalg.eigh(local_frame)
        direct = vv[:, ev > 1e-10]
        max_conjugacy_error = max(max_conjugacy_error, float(np.linalg.norm(batch - direct @ direct.T)))
        batch_frame += batch
    frame = sum(candidates.values())
    fvals, fvec = np.linalg.eigh(batch_frame)
    fvals[np.abs(fvals) < 1e-10] = 0
    av = np.linalg.eigvalsh(frame)
    rank = ambient / q
    response = mixed_trial_success(np.clip(fvals / len(representatives), 0, 1),
                                   batch_parameters(m)["random_schedule_length"])
    effect = (fvec * response) @ fvec.T
    probabilities = [float(np.trace(projector @ effect) / rank) for projector in candidates.values()]
    low = fvec[:, fvals < 0.25]
    return {
        "m": m, "copies": copies, "ambient_dimension": ambient,
        "subgroup_order": h, "candidate_batches": len(representatives),
        "binary_support_projector_error": float(np.linalg.norm(seed - binary_projector)),
        "batch_conjugacy_error": max_conjugacy_error,
        "batch_rank": int(np.count_nonzero(fvals)), "original_rank": int(np.sum(av > 1e-10)),
        "frame_minus_batches_min_eigenvalue": float(np.linalg.eigvalsh(frame - batch_frame)[0]),
        "normalized_trace_defect": float(np.trace(frame - batch_frame) / (n * rank)),
        "trace_defect_upper_bound": (h - 1) / (2 * q),
        "low_spectral_hidden_weight": float(np.trace(low.T @ frame @ low) / (n * rank)),
        "low_weight_upper_bound": 0.25,
        "null_acceptance": float(np.mean(response)),
        "hidden_acceptance_min": min(probabilities), "hidden_acceptance_max": max(probabilities),
        "support_fraction": float(np.count_nonzero(fvals) / ambient),
        "warning": "Dense small-case check, no improved general GI complexity or novelty claim.",
    }


def audit_report() -> dict:
    """Repeat all reported numerical cases and fingerprint their local sources."""
    from gi_image_reflection_probe import analyze as image_analyze
    from alternative_qft_probe import partitions

    def numerical_cases():
        return {
            "binary_images": [binary_image_reference(b, t, ell)
                              for b, t in [(1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (3, 1)]
                              for ell in range(1 << b)],
            "batches": [batch_reference(m, t, max_dimension=1200)
                        for m, t in [(1, 2), (2, 1), (2, 2), (2, 3), (3, 1), (4, 1)]],
            "subgroup_images": [image_analyze(m, t, shape)
                                for m, t in [(1, 2), (2, 1), (2, 2), (2, 3), (3, 1)]
                                for shape in partitions(m)],
        }

    first = numerical_cases()
    second = numerical_cases()
    stable = json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
    if not stable:
        raise ArithmeticError("repeated numerical audit was not identical")
    root = Path(__file__).resolve().parents[1]
    sources = ["experiments/gi_binary_fiber_reflection.py", "experiments/gi_image_reflection_probe.py",
               "experiments/gi_relative_coordinates.py", "experiments/gi_decision_amplification.py",
               "experiments/gi_pgm_probe.py", "experiments/alternative_qft_probe.py",
               "tests/test_gi_binary_fiber_reflection.py", "tests/test_gi_image_reflection_probe.py"]
    return {
        "experiment": "intermediate_image_reflections_and_commuting_batches",
        "audit_date": "2026-12-02",
        "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        "reproduction_command": "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/gi_binary_fiber_reflection.py --audit",
        "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                    "scipy": scipy.__version__, "platform": platform.platform()},
        "source_sha256": {path: hashlib.sha256((root / path).read_bytes()).hexdigest() for path in sources},
        "two_runs_identical": stable,
        "parameters": [batch_parameters(m, error) for m in (3, 10, 20, 50) for error in (0.1, 1e-6)],
        **first,
        "evidence": {
            "analytic": "Subgroup normal form, binary image/support circuits, projector-domination low tail, batch amplification, maximal commuting cluster size: Section 12 of gi-pgm-note.md.",
            "numerical": "Guarded dense verification only; no certified general spectral-gap inference.",
            "implementation": "Exact binary classical reference and dense matrices; no full reversible Gaussian-elimination or finite-gate batch circuit compiled.",
            "limits": "Factorial-scale improvement to this coset-state decoder; not a best general GI bound or novelty certificate; internal AI-assisted checks, not external peer review.",
        },
        "primary_sources": [
            {"url": "https://arxiv.org/pdf/quant-ph/9812070", "scope": "Known elementary-binary wreath-product HSP, especially sections 4.1 and 7."},
            {"url": "https://arxiv.org/pdf/quant-ph/0501044", "scope": "Section 8: coherent uniform subset-sum fibers as a PGM implementation primitive."},
            {"url": "https://arxiv.org/abs/quant-ph/9605034", "scope": "Randomized unknown-amplitude Grover schedule; our cost analysis specializes this tool."},
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", nargs="+", type=int, default=[3, 10, 20, 50])
    parser.add_argument("--audit", action="store_true", help="run both probes twice and include provenance")
    args = parser.parse_args()
    if args.audit:
        print(json.dumps(audit_report(), indent=2, allow_nan=False))
        return
    print(json.dumps({"parameters": [batch_parameters(m) for m in args.m],
                      "binary_images": [binary_image_reference(b, t, ell)
                                        for b, t in [(1, 1), (1, 2), (1, 3), (2, 1), (2, 2)]
                                        for ell in range(1 << b)],
                      "batches": [batch_reference(m, t) for m, t in [(1, 2), (2, 1), (2, 2), (2, 3), (3, 1)]]},
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
