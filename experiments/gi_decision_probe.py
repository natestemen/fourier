"""Finite-size audit of missing-harmonic subspace tests for the GI HSP.

This is an exhaustive dense classical verifier, NOT a quantum implementation.
For G=S_m wr Z_2 let chi(a,b,c)=(-1)^c.  In a t-register Fourier block,
K_I = |G|^{-1} sum_g chi(g) tensor_{j in I} R_j(g), with identity on the
other registers, projects onto the chi-isotypic subspace of the diagonal
action on I.  Every nonempty I gives K_I Q_s=0 for every hidden involution
h_s=(s,s^{-1},1), where Q_s=tensor_j (I+R_j(h_s))/2.  Consequently the
support of the positive sum T=sum_I K_I is a one-sided null-state detector.
The default also includes chi'(a,b,c)=sgn(a)sgn(b)(-1)^c: the two orthogonal
character projectors are added for each subset.  At m=1 these characters
coincide and are counted only once.  Use missing_characters='swap' to isolate
the first character.

We compare all subsets of size at most w, w=1,...,t.  This family is invariant
under register permutations, permitting *exact* Fourier-label multiset
aggregation.  A selected subset stack with L terms has Gram operator T/L;
its single-shot null acceptance is c/|G| for c distinct included characters,
irrespective of L.  Detecting the
whole support of T is a stronger operation; its cost is NOT established here.

All ranks/gaps are floating-point diagnostics with the stated tolerance,
not certified spectral bounds.  Dimension, allocation, and enumeration
guards reject entire runs instead of silently dropping sectors.
"""

from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations, combinations_with_replacement
import json
from math import comb, factorial, prod

import numpy as np
from scipy.linalg import eigh

from gi_pgm_probe import (group_elements, hidden_involutions, regular_matrix,
                          tensor_product, wreath_irreps)


def _positive_integer(value: int, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def subset_sum_trace_formulas(group_order: int, subset_count: int,
                             missing_character_count: int = 1) -> dict:
    """Regular-representation moments for any distinct nonempty subsets.

    Every K_I has normalized trace c/g, and for I!=J the normalized trace
    of K_I K_J is c^2/g^2.  This follows from the regular character: at a
    register in I symmetric-difference J one group variable must be e;
    nonemptiness then forces the other variable to be e as well.
    """
    _positive_integer(group_order, "group_order")
    _positive_integer(subset_count, "subset_count")
    _positive_integer(missing_character_count, "missing_character_count")
    if missing_character_count > group_order:
        raise ValueError("missing_character_count cannot exceed group_order")
    density = missing_character_count / group_order
    mean = subset_count * density
    variance = mean * (1 - density)
    return {
        "null_mean": mean,
        "null_variance": variance,
        "null_second_moment": variance + mean ** 2,
        "null_support_fraction_lower_bound": subset_count / (group_order / missing_character_count + subset_count - 1),
        "null_support_fraction_upper_bound": min(1.0, subset_count * density),
        "normalized_stack_null_acceptance": density,
    }


class MissingHarmonicProjectors:
    """Cached character averages, with explicit dense-allocation guards."""

    def __init__(self, m: int, *, max_block_dimension: int = 512,
                 max_matrix_entries: int = 8_000_000, missing_characters: str = "both"):
        _positive_integer(m, "m")
        _positive_integer(max_block_dimension, "max_block_dimension")
        _positive_integer(max_matrix_entries, "max_matrix_entries")
        if missing_characters not in ("swap", "both"):
            raise ValueError("missing_characters must be 'swap' or 'both'")
        self.m = m
        self.missing_characters = missing_characters
        self.character_count = 2 if missing_characters == "both" and m >= 2 else 1
        self.max_block_dimension = max_block_dimension
        self.max_matrix_entries = max_matrix_entries
        self.irreps = wreath_irreps(m)
        group_order = 2 * factorial(m) ** 2
        # Sum_irrep d_irrep^2=|G|, so the complete local matrix cache is g^2.
        if group_order ** 2 > max_matrix_entries:
            raise ValueError("local representation cache exceeds matrix entry guard")
        self.elements = group_elements(m)
        def sign(p):
            return (-1) ** sum(p[i] > p[j] for i in range(len(p)) for j in range(i + 1, len(p)))
        self.characters = tuple((1 - 2 * g[2]) * (
            1 + sign(g[0]) * sign(g[1]) if self.character_count == 2 else 1)
            for g in self.elements)
        self.local = tuple(tuple(irrep.matrix(g) for g in self.elements)
                           for irrep in self.irreps)
        self._cache: dict[tuple[int, ...], np.ndarray] = {}
        self._cache_entries = group_order ** 2

    def _labels(self, labels: tuple[int, ...]) -> tuple[int, ...]:
        labels = tuple(labels)
        if not labels or any(not isinstance(i, int) or isinstance(i, bool)
                             or not 0 <= i < len(self.irreps) for i in labels):
            raise ValueError("labels must be nonempty valid irrep indices")
        if prod(self.irreps[i].degree for i in labels) > self.max_block_dimension:
            raise ValueError("missing-harmonic block exceeds dimension guard")
        return labels

    def active(self, labels: tuple[int, ...]) -> np.ndarray:
        """Projector on the active tensor factors only, in their given order."""
        labels = self._labels(labels)
        if labels not in self._cache:
            d = prod(self.irreps[i].degree for i in labels)
            if self._cache_entries + d * d > self.max_matrix_entries:
                raise ValueError("projector cache exceeds matrix entry guard; no sectors dropped")
            if len(labels) == 1:
                # Schur orthogonality: only selected one-dimensional irreps contribute.
                irrep = self.irreps[labels[0]]
                shapes = ((self.m,), (1,) * self.m) if self.character_count == 2 else ((self.m,),)
                is_character = irrep.left == irrep.right and irrep.left in shapes and irrep.sign == -1
                value = np.eye(d) if is_character else np.zeros((d, d))
            else:
                value = np.zeros((d, d))
                for k, character in enumerate(self.characters):
                    value += character * tensor_product(self.local[i][k] for i in labels)
                value /= len(self.elements)
                value = (value + value.T) / 2
            value.setflags(write=False)
            self._cache[labels] = value
            self._cache_entries += d * d
        return self._cache[labels]

    def subset(self, labels: tuple[int, ...], registers: tuple[int, ...]) -> np.ndarray:
        """Embed the character projector into specified zero-based registers.

        Empty I has zero character average, not identity, because chi is
        nontrivial.  Inactive factors are restored by a tensor-axis permutation.
        """
        labels = self._labels(labels)
        registers = tuple(registers)
        if len(set(registers)) != len(registers) or any(
                not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < len(labels)
                for i in registers):
            raise ValueError("register positions must be distinct valid indices")
        dims = tuple(self.irreps[i].degree for i in labels)
        if not registers:
            return np.zeros((prod(dims), prod(dims)))
        active = tuple(sorted(registers))
        inactive = tuple(i for i in range(len(labels)) if i not in active)
        order = active + inactive
        k = self.active(tuple(labels[i] for i in active))
        matrix = np.kron(k, np.eye(prod(dims[i] for i in inactive)))
        ordered_dims = tuple(dims[i] for i in order)
        inverse_order = tuple(order.index(i) for i in range(len(labels)))
        axes = inverse_order + tuple(i + len(labels) for i in inverse_order)
        return matrix.reshape(ordered_dims * 2).transpose(axes).reshape(prod(dims), prod(dims))

    def sums_by_weight(self, labels: tuple[int, ...]) -> tuple[np.ndarray, ...]:
        """Return T_w=sum_{|I|=w} K_I for w=1,...,t (not cumulative)."""
        labels = self._labels(labels)
        d = prod(self.irreps[i].degree for i in labels)
        sums = []
        for weight in range(1, len(labels) + 1):
            total = np.zeros((d, d))
            for registers in combinations(range(len(labels)), weight):
                total += self.subset(labels, registers)
            sums.append(total)
        return tuple(sums)


def missing_harmonic_projector(m: int, labels: tuple[int, ...], registers: tuple[int, ...],
                               *, max_block_dimension: int = 512,
                               missing_characters: str = "both") -> np.ndarray:
    return MissingHarmonicProjectors(m, max_block_dimension=max_block_dimension,
                                    missing_characters=missing_characters).subset(labels, registers)


def _spectrum(matrix: np.ndarray, tolerance: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values, vectors = eigh((matrix + matrix.T) / 2, check_finite=False, driver="evr")
    threshold = tolerance * max(1, float(values[-1]))
    if values[0] < -10 * threshold:
        raise ArithmeticError("significantly negative eigenvalue in a positive projector sum")
    return values, vectors, values > threshold


def analyze(m: int, copies: int, *, max_block_dimension: int = 512,
            max_matrix_entries: int = 8_000_000, max_label_multisets: int = 100_000,
            max_subsets: int = 4095, spectral_tolerance: float = 1e-11,
            missing_characters: str = "both") -> dict:
    """Compare permutation-invariant families 1<=|I|<=w, without sampling."""
    for name, value in (("m", m), ("copies", copies), ("max_block_dimension", max_block_dimension),
                        ("max_matrix_entries", max_matrix_entries),
                        ("max_label_multisets", max_label_multisets), ("max_subsets", max_subsets)):
        _positive_integer(value, name)
    if not np.isfinite(spectral_tolerance) or not 0 < spectral_tolerance < 1e-3:
        raise ValueError("spectral_tolerance must lie strictly between 0 and 1e-3")
    irreps = wreath_irreps(m)
    largest_block = max(irrep.degree for irrep in irreps) ** copies
    if largest_block > max_block_dimension:
        raise ValueError("largest block exceeds dimension guard; no sectors have been dropped")
    multiset_count = comb(len(irreps) + copies - 1, copies)
    if multiset_count > max_label_multisets or 2 ** copies - 1 > max_subsets:
        raise ValueError("complete enumeration exceeds count guard; no sectors have been dropped")
    if (copies + 6) * largest_block ** 2 > max_matrix_entries:
        raise ValueError("working block matrices exceed matrix entry guard")
    factory = MissingHarmonicProjectors(m, max_block_dimension=max_block_dimension,
                                       max_matrix_entries=max_matrix_entries,
                                       missing_characters=missing_characters)
    hypotheses = hidden_involutions(m)
    local_projectors = tuple(tuple((np.eye(irrep.degree) + irrep.matrix(h)) / 2
                                   for h in hypotheses) for irrep in irreps)
    n = factorial(m)
    g = 2 * n * n
    ambient = g ** copies
    candidate_rank = ambient // (2 ** copies)
    covered_dimension = 0
    kernel_rank = 0
    stats = [dict(rank=0, trace=0.0, squared_trace=0.0, max_eigenvalue=0.0,
                  min_positive_eigenvalue=None, mixture_false_positive=0.0,
                  max_annihilation_frobenius=0.0, max_support_annihilation_frobenius=0.0,
                  max_kernel_leakage_frobenius=0.0, discarded_positive_trace=0.0)
             for _ in range(copies)]
    for labels in combinations_with_replacement(range(len(irreps)), copies):
        degrees = tuple(irreps[i].degree for i in labels)
        d = prod(degrees)
        orbit = factorial(copies) // prod(factorial(c) for c in Counter(labels).values())
        weight = orbit * d  # regular-representation multiplicity times permutation orbit
        covered_dimension += weight * d
        a = np.zeros((d, d))
        for s in range(n):
            a += tensor_product(local_projectors[i][s] for i in labels)
        a_values, a_vectors, a_positive = _spectrum(a, spectral_tolerance)
        kernel_rank += weight * int(np.count_nonzero(~a_positive))
        a_support = a_vectors[:, a_positive] @ a_vectors[:, a_positive].T
        total = np.zeros((d, d))
        for w, by_weight in enumerate(factory.sums_by_weight(labels)):
            total += by_weight
            values, vectors, positive = _spectrum(total, spectral_tolerance)
            projector = vectors[:, positive] @ vectors[:, positive].T
            item = stats[w]
            item["rank"] += weight * int(np.count_nonzero(positive))
            item["trace"] += weight * float(np.trace(total))
            item["squared_trace"] += weight * float(np.sum(total * total.T))
            item["max_eigenvalue"] = max(item["max_eigenvalue"], float(values[-1]))
            if np.any(positive):
                least = float(values[positive][0])
                item["min_positive_eigenvalue"] = (least if item["min_positive_eigenvalue"] is None
                                                   else min(least, item["min_positive_eigenvalue"]))
            item["mixture_false_positive"] += weight * float(np.sum(projector * a.T)) / (n * candidate_rank)
            item["max_annihilation_frobenius"] = max(item["max_annihilation_frobenius"],
                                                     float(np.linalg.norm(total @ a, "fro")))
            item["max_support_annihilation_frobenius"] = max(item["max_support_annihilation_frobenius"],
                                                             float(np.linalg.norm(projector @ a, "fro")))
            item["max_kernel_leakage_frobenius"] = max(item["max_kernel_leakage_frobenius"],
                                                       float(np.linalg.norm(projector @ a_support, "fro")))
            item["discarded_positive_trace"] += weight * float(np.sum(np.maximum(values[~positive], 0)))
    if covered_dimension != ambient:
        raise ArithmeticError("Fourier coverage is incomplete")
    families = []
    for w, item in enumerate(stats, 1):
        count = sum(comb(copies, j) for j in range(1, w + 1))
        formulas = subset_sum_trace_formulas(g, count, factory.character_count)
        null_mean = item.pop("trace") / ambient
        null_second = item.pop("squared_trace") / ambient
        minimum = item["min_positive_eigenvalue"]
        item.update(max_subset_weight=w, subset_count=count,
                    null_detection_probability=item["rank"] / ambient,
                    equal_prior_one_sided_success=(1 + item["rank"] / ambient - item["mixture_false_positive"]) / 2,
                    fraction_of_available_kernel_detected=item["rank"] / kernel_rank,
                    undetected_kernel_fraction=(kernel_rank - item["rank"]) / ambient,
                    null_mean=null_mean, null_variance=null_second - null_mean ** 2,
                    null_second_moment=null_second, analytic=formulas,
                    null_mean_formula_error=abs(null_mean - formulas["null_mean"]),
                    null_second_moment_formula_error=abs(null_second - formulas["null_second_moment"]),
                    normalized_max_eigenvalue=item["max_eigenvalue"] / count,
                    normalized_min_positive_eigenvalue=None if minimum is None else minimum / count,
                    normalized_stack_null_acceptance=null_mean / count)
        item["discarded_positive_trace"] /= ambient
        families.append(item)
    return dict(m=m, copies=copies, candidate_count=n, group_order=g, ambient_dimension=ambient,
                missing_characters=missing_characters, missing_character_count=factory.character_count,
                fourier_irrep_count=len(irreps), label_multisets=multiset_count,
                ordered_irrep_tuples=len(irreps) ** copies, complete_fourier_coverage=True,
                covered_dimension_fraction=covered_dimension / ambient,
                frame_kernel_rank=kernel_rank, frame_kernel_fraction=kernel_rank / ambient,
                families=families, spectral_tolerance=spectral_tolerance,
                warning="Dense floating-point audit only; no efficient subspace measurement or certified gap is proved.")


def dense_reference(m: int, copies: int, *, max_dimension: int = 512,
                    spectral_tolerance: float = 1e-11, missing_characters: str = "both") -> dict:
    """Independent full regular-representation reference for tiny instances."""
    _positive_integer(m, "m")
    _positive_integer(copies, "copies")
    if missing_characters not in ("swap", "both"):
        raise ValueError("missing_characters must be 'swap' or 'both'")
    g = 2 * factorial(m) ** 2
    d = g ** copies
    if d > max_dimension:
        raise ValueError("full regular matrix exceeds dimension guard")
    elements = group_elements(m)
    matrices = tuple(regular_matrix(m, x) for x in elements)
    single = tuple((np.eye(g) + regular_matrix(m, h)) / 2 for h in hidden_involutions(m))
    a = sum(tensor_product([p] * copies) for p in single)
    _, _, a_positive = _spectrum(a, spectral_tolerance)
    total = np.zeros((d, d))
    families = []
    for w in range(1, copies + 1):
        for active in combinations(range(copies), w):
            for element, matrix in zip(elements, matrices):
                character = 1 - 2 * element[2]
                if missing_characters == "both" and m >= 2:
                    # Independent sign evaluation via permutation determinants.
                    sign_a = round(np.linalg.det(np.eye(m)[np.array(element[0]) - 1]))
                    sign_b = round(np.linalg.det(np.eye(m)[np.array(element[1]) - 1]))
                    character *= 1 + sign_a * sign_b
                total += (character / g) * tensor_product(
                    matrix if j in active else np.eye(g) for j in range(copies))
        values, vectors, positive = _spectrum(total, spectral_tolerance)
        support = vectors[:, positive] @ vectors[:, positive].T
        families.append(dict(rank=int(np.count_nonzero(positive)),
                             null_detection_probability=float(np.mean(positive)),
                             null_mean=float(np.trace(total)) / d,
                             null_second_moment=float(np.sum(total * total.T)) / d,
                             max_eigenvalue=float(values[-1]),
                             min_positive_eigenvalue=float(values[positive][0]) if np.any(positive) else None,
                             mixture_false_positive=float(np.sum(support * a.T)) / (factorial(m) * d / 2 ** copies)))
    return dict(frame_kernel_rank=int(np.count_nonzero(~a_positive)), families=families)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, default=3)
    parser.add_argument("--copies", type=int, default=3)
    parser.add_argument("--max-block-dimension", type=int, default=512)
    parser.add_argument("--missing-characters", choices=("swap", "both"), default="both")
    args = parser.parse_args()
    print(json.dumps(analyze(args.m, args.copies, max_block_dimension=args.max_block_dimension,
                             missing_characters=args.missing_characters), indent=2))


if __name__ == "__main__":
    main()
