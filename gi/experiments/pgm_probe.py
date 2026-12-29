"""Small-instance mixed-state PGM audit for the graph-isomorphism HSP family.

This is a dense classical verifier, NOT an efficient quantum circuit.  The
group is G = S_m wr Z_2 with |G| = 2(m!)^2.  The N=m! nontrivial hypotheses
are H_s={e,h_s}, h_s=(s,s^{-1},1), and their actual coset density matrices
are rho_s=(I+R(h_s))/|G|.  The uniform candidate mixture on t copies is
sum_s rho_s^{tensor t}/N, NOT (sum_s rho_s/N)^{tensor t}.

Fourier blocks avoid enumerating |G|^t-dimensional matrices.  Each block
is still explicitly diagonalized, so the probe gives no asymptotic circuit
bound.  All irrep-label tuples are included, compressed only by permutation
of the t registers.  A dimension guard rejects a run rather than silently
discarding large blocks.  Eigenvalues below a stated relative numerical
tolerance are treated as zero; this is not a certified spectral gap.

For Q_s=P_s^{tensor t}, P_s=(I+R(h_s))/2, A=sum_s Q_s, the nontrivial PGM
effects are A^{-1/2}Q_s A^{-1/2} on supp(A).  The binary equal-prior test
compares H0 to the uniform nontrivial mixture and has effects
E1=L/(I+L), E0=1/(I+L), L=2^t A/N.  These formulas concern different tasks:
identifying s versus deciding trivial/nontrivial.

The right-regular representation is defined by R(g)|x>=|x g^{-1}>.  All
Young matrices below are real, so the opposite Fourier convention only
changes the equivalent matrix realization, not any reported probability.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations_with_replacement, permutations, product
import json
from math import factorial, prod, sqrt

import numpy as np
from scipy.linalg import eigh

from experiments.alternative_qft_probe import dimension, partitions, representation

Permutation = tuple[int, ...]
Element = tuple[Permutation, Permutation, int]


def compose(a: Permutation, b: Permutation) -> Permutation:
    """a after b, with one-based image lists."""
    return tuple(a[i - 1] for i in b)


def inverse(p: Permutation) -> Permutation:
    answer = [0] * len(p)
    for i, j in enumerate(p, 1):
        answer[j - 1] = i
    return tuple(answer)


def multiply(g: Element, h: Element) -> Element:
    a, b, flip = g
    c, d, other_flip = h
    if flip:
        c, d = d, c
    return compose(a, c), compose(b, d), flip ^ other_flip


def group_inverse(g: Element) -> Element:
    a, b, flip = g
    return (inverse(b), inverse(a), 1) if flip else (inverse(a), inverse(b), 0)


def group_elements(m: int) -> tuple[Element, ...]:
    _check_positive(m, "m")
    perms = tuple(permutations(range(1, m + 1)))
    return tuple((a, b, flip) for a, b, flip in product(perms, perms, (0, 1)))


def hidden_involutions(m: int) -> tuple[Element, ...]:
    _check_positive(m, "m")
    return tuple((s, inverse(s), 1) for s in permutations(range(1, m + 1)))


def _check_positive(value: int, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


@lru_cache(maxsize=None)
def _young(shape: tuple[int, ...], p: Permutation) -> np.ndarray:
    value = representation(shape, p)
    value.setflags(write=False)
    return value


@lru_cache(maxsize=None)
def _swap(d: int) -> np.ndarray:
    result = np.zeros((d * d, d * d))
    for i, j in product(range(d), repeat=2):
        result[j * d + i, i * d + j] = 1
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class WreathIrrep:
    left: tuple[int, ...]
    right: tuple[int, ...]
    sign: int = 0

    @property
    def degree(self) -> int:
        d, e = dimension(self.left), dimension(self.right)
        return d * e if self.sign else 2 * d * e

    def matrix(self, g: Element) -> np.ndarray:
        """Explicit irrep in a fixed tensor-factor ordering.

        For unequal shapes, both sectors use V_left tensor V_right;
        the second sector interchanges the group factors, not the wires.
        This is equivalent to the usual V_left tensor V_right direct sum
        V_right tensor V_left convention by a fixed factor swap.
        """
        a, b, flip = g
        if self.sign:
            result = np.kron(_young(self.left, a), _young(self.left, b))
            return result @ (self.sign * _swap(dimension(self.left))) if flip else result
        first = np.kron(_young(self.left, a), _young(self.right, b))
        second = np.kron(_young(self.left, b), _young(self.right, a))
        zero = np.zeros_like(first)
        return np.block([[zero, first], [second, zero]]) if flip else np.block(
            [[first, zero], [zero, second]])


def wreath_irreps(m: int) -> tuple[WreathIrrep, ...]:
    _check_positive(m, "m")
    shapes = partitions(m)
    unequal = tuple(WreathIrrep(a, b) for i, a in enumerate(shapes) for b in shapes[i + 1:])
    equal = tuple(WreathIrrep(a, a, sign) for a in shapes for sign in (1, -1))
    result = unequal + equal
    assert sum(irrep.degree ** 2 for irrep in result) == 2 * factorial(m) ** 2
    return result


def regular_matrix(m: int, g: Element) -> np.ndarray:
    elements = group_elements(m)
    lookup = {x: i for i, x in enumerate(elements)}
    result = np.zeros((len(elements), len(elements)))
    inv = group_inverse(g)
    for column, x in enumerate(elements):
        result[lookup[multiply(x, inv)], column] = 1
    return result


def tensor_product(matrices) -> np.ndarray:
    answer = np.ones((1, 1))
    for matrix in matrices:
        answer = np.kron(answer, matrix)
    return answer


def subset_class_average(m: int, labels: tuple[int, ...], registers: tuple[int, ...],
                         *, max_block_dimension: int = 512) -> np.ndarray:
    """C_I = average_s tensor_j R_j(h_s)^{[j in I]} in one Fourier block.

    Both irrep labels and register positions are zero-based.  The empty
    subset gives identity.  Overlapping subsets need not yield commuting
    averages, despite each being a central class average for its own
    diagonal action.  This is a dense diagnostic, not a circuit primitive.
    """
    irreps = wreath_irreps(m)
    if not labels or any(not isinstance(i, int) or not 0 <= i < len(irreps) for i in labels):
        raise ValueError("labels must be a nonempty tuple of valid irrep indices")
    if len(set(registers)) != len(registers) or any(
            not isinstance(i, int) or not 0 <= i < len(labels) for i in registers):
        raise ValueError("register positions must be distinct valid indices")
    selected = tuple(irreps[i] for i in labels)
    block_dimension = prod(irrep.degree for irrep in selected)
    if block_dimension > max_block_dimension:
        raise ValueError("class-average block exceeds dimension guard")
    hypotheses = hidden_involutions(m)
    active = set(registers)
    return sum(tensor_product(irrep.matrix(h) if j in active else np.eye(irrep.degree)
                              for j, irrep in enumerate(selected)) for h in hypotheses) / len(hypotheses)


def raw_acceptance(candidate_count: int, copies: int) -> float:
    _check_positive(candidate_count, "candidate_count")
    _check_positive(copies, "copies")
    return (1 + (candidate_count - 1) * 2.0 ** (-copies)) / candidate_count


def identification_dimension_bound(candidate_count: int, copies: int) -> float:
    _check_positive(candidate_count, "candidate_count")
    _check_positive(copies, "copies")
    return min(1.0, 2.0 ** copies / candidate_count)


def _spectral_block(projectors: tuple[np.ndarray, ...], copies: int, tolerance: float,
                    bulk_lower: float, bulk_upper: float) -> dict:
    """Unnormalized block statistics; candidate zero suffices by covariance."""
    n = len(projectors)
    a = np.sum(projectors, axis=0)
    a = (a + a.T) / 2
    values, vectors = eigh(a, check_finite=False, driver="evr")
    threshold = tolerance * max(1.0, float(values[-1]))
    if values[0] < -10 * threshold:
        raise ArithmeticError("projector sum has a significantly negative eigenvalue")
    positive = values > threshold
    clipped = np.maximum(values, 0)
    inverse_roots = np.zeros_like(values)
    inverse_roots[positive] = 1 / np.sqrt(values[positive])
    p = projectors[0]
    rotated = vectors.T @ p @ vectors
    identification_trace = float(np.sum(
        rotated ** 2 * inverse_roots[:, None] * inverse_roots[None, :]))
    likelihood = (2.0 ** copies / n) * clipped
    binary_negative = float(np.sum(1 / (1 + likelihood)))
    binary_positive = float(np.sum(likelihood ** 2 / (1 + likelihood)))
    return {
        "dimension": len(values),
        "rank": int(np.count_nonzero(positive)),
        "min_positive_eigenvalue": float(values[positive][0]) if np.any(positive) else None,
        "max_eigenvalue": float(clipped[-1]),
        "identification_trace": identification_trace,
        "raw_acceptance_trace": float(np.sum(a * p.T)) / n,
        "candidate_projector_trace": float(np.trace(p)),
        "frame_trace": float(np.sum(clipped)),
        "frame_squared_trace": float(np.sum(clipped ** 2)),
        "binary_true_negative_trace": binary_negative,
        "binary_true_positive_trace": binary_positive,
        "binary_helstrom_absolute_trace": float(np.sum(np.abs(likelihood - 1))),
        "binary_likelihood_squared_distance_trace": float(np.sum((likelihood - 1) ** 2)),
        "discarded_frame_trace": float(np.sum(clipped[~positive])),
        "bulk_low_frame_trace": float(np.sum(clipped[clipped < bulk_lower])),
        "bulk_high_frame_trace": float(np.sum(clipped[clipped > bulk_upper])),
    }


def analyze(m: int, copies: int, *, max_block_dimension: int = 512,
            spectral_tolerance: float = 1e-11,
            bulk_lower: float = 0.1, bulk_upper: float = 20.0,
            max_matrix_entries: int = 8_000_000) -> dict:
    """Exhaustive Fourier-block audit with no unreported omitted sectors."""
    _check_positive(m, "m")
    _check_positive(copies, "copies")
    _check_positive(max_block_dimension, "max_block_dimension")
    _check_positive(max_matrix_entries, "max_matrix_entries")
    if not np.isfinite(spectral_tolerance) or not 0 < spectral_tolerance < 1e-3:
        raise ValueError("spectral_tolerance must lie strictly between 0 and 1e-3")
    if not (np.isfinite(bulk_lower) and np.isfinite(bulk_upper)
            and 0 < bulk_lower < bulk_upper):
        raise ValueError("bulk spectral cutoffs must satisfy 0 < lower < upper")
    irreps = wreath_irreps(m)
    largest_block = max(irrep.degree for irrep in irreps) ** copies
    if largest_block > max_block_dimension:
        raise ValueError(f"largest block dimension {largest_block} exceeds guard {max_block_dimension}; "
                         "no sectors have been sampled or dropped")
    n = factorial(m)
    group_order = 2 * n * n
    local_entries = n * group_order
    largest_projector_entries = n * largest_block ** 2
    if max(local_entries, largest_projector_entries) > max_matrix_entries:
        raise ValueError("candidate matrix allocation exceeds entry guard; no sectors have been dropped")
    hypotheses = hidden_involutions(m)
    ambient = group_order ** copies
    local = tuple(tuple((np.eye(irrep.degree) + irrep.matrix(h)) / 2 for h in hypotheses)
                  for irrep in irreps)
    totals = Counter()
    smallest = None
    largest = 0.0
    blocks = 0
    ordered_labels = 0
    for labels in combinations_with_replacement(range(len(irreps)), copies):
        repeats = prod(factorial(count) for count in Counter(labels).values())
        orbit = factorial(copies) // repeats
        multiplicity = prod(irreps[label].degree for label in labels)
        weight = orbit * multiplicity
        ordered_labels += orbit
        projectors = tuple(tensor_product(local[label][s] for label in labels) for s in range(n))
        stats = _spectral_block(projectors, copies, spectral_tolerance, bulk_lower, bulk_upper)
        for key, value in stats.items():
            if key not in ("min_positive_eigenvalue", "max_eigenvalue"):
                totals[key] += weight * value
        low = stats["min_positive_eigenvalue"]
        if low is not None:
            smallest = low if smallest is None else min(smallest, low)
        largest = max(largest, stats["max_eigenvalue"])
        blocks += 1
    assert int(totals["dimension"]) == ambient
    expected_raw = raw_acceptance(n, copies)
    beta = n * expected_raw
    mixture_scale = 2.0 ** copies / (n * ambient)
    result = {
        "m": m,
        "permutation_degree": 2 * m,
        "copies": copies,
        "candidate_count": n,
        "group_order": group_order,
        "ambient_dimension": ambient,
        "fourier_irrep_count": len(irreps),
        "ordered_irrep_tuples": ordered_labels,
        "evaluated_label_multisets": blocks,
        "largest_block_dimension": largest_block,
        "local_candidate_matrix_entries": local_entries,
        "largest_joint_projector_entries": largest_projector_entries,
        "complete_fourier_coverage": True,
        "covered_dimension_fraction": totals["dimension"] / ambient,
        "spectral_tolerance": spectral_tolerance,
        "frame_rank": int(totals["rank"]),
        "frame_support_fraction": totals["rank"] / ambient,
        "frame_min_positive_eigenvalue": smallest,
        "frame_max_eigenvalue": largest,
        "frame_condition_number_on_support": largest / smallest if smallest else None,
        "stack_min_positive_singular_value": sqrt(smallest / n) if smallest else None,
        "stack_max_singular_value": sqrt(largest / n),
        "nontrivial_pgm_identification_success": 2.0 ** copies * totals["identification_trace"] / ambient,
        "identification_dimension_upper_bound": identification_dimension_bound(n, copies),
        "identification_pgm_lower_bound": 1 / beta,
        "frame_moment_beta": beta,
        "raw_stack_acceptance": 2.0 ** copies * totals["raw_acceptance_trace"] / ambient,
        "raw_stack_acceptance_formula": expected_raw,
        "binary_equal_prior_pgm_success": (
            totals["binary_true_negative_trace"] + totals["binary_true_positive_trace"]) / (2 * ambient),
        "binary_pgm_true_negative": totals["binary_true_negative_trace"] / ambient,
        "binary_pgm_true_positive": totals["binary_true_positive_trace"] / ambient,
        "binary_equal_prior_helstrom_success": 0.5 + totals["binary_helstrom_absolute_trace"] / (4 * ambient),
        "binary_purity_distance": totals["binary_likelihood_squared_distance_trace"] / ambient ** 2,
        "binary_purity_distance_formula": (2.0 ** copies - 1) / (n * ambient),
        "binary_helstrom_purity_upper_bound": min(1.0, 0.5 + 0.25 * sqrt((2.0 ** copies - 1) / n)),
        "candidate_trace_normalization_error": abs(2.0 ** copies * totals["candidate_projector_trace"] / ambient - 1),
        "frame_trace_relative_error": abs(totals["frame_trace"] / (n * ambient / 2.0 ** copies) - 1),
        "frame_second_moment_relative_error": abs(
            totals["frame_squared_trace"] / (beta * n * ambient / 2.0 ** copies) - 1),
        "discarded_mixture_weight": totals["discarded_frame_trace"] * 2.0 ** copies / (n * ambient),
        "bulk_spectral_interval": [bulk_lower, bulk_upper],
        "bulk_low_mixture_weight": totals["bulk_low_frame_trace"] * mixture_scale,
        "bulk_high_mixture_weight": totals["bulk_high_frame_trace"] * mixture_scale,
        "bulk_retained_mixture_weight": 1 - (totals["bulk_low_frame_trace"] + totals["bulk_high_frame_trace"]) * mixture_scale,
        "bulk_low_weight_upper_bound": min(1.0, bulk_lower),
        "bulk_high_weight_upper_bound": min(1.0, beta / bulk_upper),
        "interpretation": "Dense numerical reference; neither an efficient circuit nor an asymptotic lower bound.",
    }
    result["raw_acceptance_formula_error"] = abs(result["raw_stack_acceptance"] - expected_raw)
    result["binary_purity_formula_relative_error"] = abs(
        result["binary_purity_distance"] / result["binary_purity_distance_formula"] - 1)
    return result


def dense_reference(m: int, copies: int, *, max_dimension: int = 512) -> dict:
    """Independent full right-regular audit, evaluating every candidate."""
    _check_positive(m, "m")
    _check_positive(copies, "copies")
    n = factorial(m)
    group_order = 2 * n * n
    ambient = group_order ** copies
    if ambient > max_dimension:
        raise ValueError("dense regular representation exceeds dimension guard")
    projectors = tuple(tensor_product([(np.eye(group_order) + regular_matrix(m, h)) / 2] * copies)
                       for h in hidden_involutions(m))
    a = sum(projectors)
    values, vectors = eigh(a)
    roots = np.zeros_like(values)
    positive = values > 1e-10
    roots[positive] = 1 / np.sqrt(values[positive])
    inverse_root = (vectors * roots) @ vectors.T
    effects = tuple(inverse_root @ p @ inverse_root for p in projectors)
    states = tuple(2.0 ** copies * p / ambient for p in projectors)
    successes = [float(np.trace(e @ rho)) for e, rho in zip(effects, states)]
    likelihood = (2.0 ** copies / n) * np.maximum(values, 0)
    difference = sum(states) / n - np.eye(ambient) / ambient
    return {
        "nontrivial_pgm_identification_success": float(np.mean(successes)),
        "candidate_identification_successes": successes,
        "raw_stack_acceptance": float(np.mean([np.trace(a @ rho) / n for rho in states])),
        "binary_equal_prior_pgm_success": float(np.sum((1 + likelihood ** 2) / (1 + likelihood)) / (2 * ambient)),
        "binary_equal_prior_helstrom_success": 0.5 + float(np.sum(np.abs(likelihood - 1))) / (4 * ambient),
        "binary_purity_distance": float(np.trace(difference @ difference)),
        "frame_rank": int(np.count_nonzero(positive)),
        "effect_completeness_error": float(np.linalg.norm(sum(effects) - (vectors[:, positive] @ vectors[:, positive].T))),
        "mixture_trace": float(np.trace(sum(states) / n)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--copies", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--max-block-dimension", type=int, default=512)
    args = parser.parse_args()
    results = [analyze(m, t, max_block_dimension=args.max_block_dimension)
               for m in args.m for t in args.copies]
    print(json.dumps({"experiment": "gi_mixed_state_pgm_fourier_audit", "results": results}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
