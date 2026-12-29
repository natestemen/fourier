"""Where does decision information live after Fourier-label measurement?

Dense finite-size audit, NOT an efficient measurement implementation.
For G=S_m wr Z_2, write h_e=(e,e,1), k_s=(s,e,0), and h_s=k_s h_e k_s^-1.
In a t-register wreath Fourier block, Q_s=U_s Q_e U_s^dagger with
U_s=tensor_j R_j(k_s).  Hence A=sum_s Q_s=N Twirl_{S_m}(Q_e), N=m!.
It commutes with this diagonal S_m action, but need not be scalar on an
isotypic sector: Schur's lemma gives A=direct_sum_nu I_{d_nu} tensor B_nu,
where B_nu acts on the multiplicity space, not necessarily a scalar.

In fact the extra diagonal irrep LABEL gives no additional decision
information.  For every local wreath irrep R and permutation s,
Tr[R(k_s)P_e]=c_R Tr[R(k_s)], where c_R=1/2 for unequal shapes and
c_R=(1+sign/d_lambda)/2 for equal shapes.  The unequal-shape flip character
is zero; the equal-shape flip character is sign*chi_lambda(s).  Tensoring
and character averaging give Tr(P_nu A)=N(prod_j c_Rj)Tr(P_nu).  Thus every
nonempty isotypic sector has the same frame mean, fixed by the local labels.

We compare binary equal-prior Helstrom success for (a) local wreath irrep
labels alone, (b) those labels plus the diagonal S_m irrep label, and (c)
the complete state.  The difference (c)-(b) measures decision information
inside the multiplicity spaces that these labels discard.  We also compare
one-sided detection of the null state by zero-likelihood sectors versus the
entire kernel of A.  No efficient implementation of the joint label
measurement, Clebsch--Gordan transform, or multiplicity measurement is claimed.

The actual alternatives are rho_0=I/D and rho_1=2^t A/(N D), D=|G|^t;
the latter is a mixture of tensor powers, NOT a tensor power of the mixture.
Regular-representation multiplicities are included exactly.  Label multiset
compression uses only permutation symmetry of the t registers.  Ranks,
scalarity, and gaps are floating-point diagnostics, not certified results.
"""

from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations_with_replacement, permutations, product
import json
from math import comb, factorial, prod

import numpy as np
from scipy.linalg import eigh

from experiments.alternative_qft_probe import dimension, partitions, representation
from .pgm_probe import (group_elements, hidden_involutions, regular_matrix,
                          tensor_product, wreath_irreps)


def _positive_integer(value: int, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _tolerance(value: float) -> None:
    if not np.isfinite(value) or not 0 < value < 1e-3:
        raise ValueError("spectral_tolerance must lie strictly between 0 and 1e-3")


class CovariantBlocks:
    """Local matrices for the diagonal S_m action and hidden involutions."""

    def __init__(self, m: int, *, max_block_dimension: int = 512,
                 max_matrix_entries: int = 8_000_000):
        for name, value in (("m", m), ("max_block_dimension", max_block_dimension),
                            ("max_matrix_entries", max_matrix_entries)):
            _positive_integer(value, name)
        self.m = m
        self.n = factorial(m)
        self.group_order = 2 * self.n ** 2
        self.max_block_dimension = max_block_dimension
        self.max_matrix_entries = max_matrix_entries
        self.irreps = wreath_irreps(m)
        self.shapes = partitions(m)
        # Each of the two local caches has N sum_irrep d_irrep^2=N|G| entries.
        if 2 * self.n * self.group_order > max_matrix_entries:
            raise ValueError("local matrix caches exceed matrix entry guard")
        self.identity = tuple(range(1, m + 1))
        self.permutations = tuple(permutations(self.identity))
        self.characters = tuple(tuple(float(np.trace(representation(shape, s)))
                                      for s in self.permutations) for shape in self.shapes)
        self.diagonal_local = tuple(tuple(irrep.matrix((s, self.identity, 0))
                                          for s in self.permutations) for irrep in self.irreps)
        self.candidate_local = tuple(tuple((np.eye(irrep.degree) + irrep.matrix(h)) / 2
                                           for h in hidden_involutions(m)) for irrep in self.irreps)

    def labels(self, labels: tuple[int, ...]) -> tuple[int, ...]:
        labels = tuple(labels)
        if not labels or any(not isinstance(i, int) or isinstance(i, bool)
                             or not 0 <= i < len(self.irreps) for i in labels):
            raise ValueError("labels must be nonempty valid wreath irrep indices")
        d = prod(self.irreps[i].degree for i in labels)
        if d > self.max_block_dimension:
            raise ValueError("Fourier block exceeds dimension guard")
        if (self.n + len(self.shapes) + 8) * d ** 2 > self.max_matrix_entries:
            raise ValueError("working block matrices exceed matrix entry guard")
        return labels

    def frame(self, labels: tuple[int, ...]) -> np.ndarray:
        labels = self.labels(labels)
        return sum(tensor_product(self.candidate_local[i][s] for i in labels)
                   for s in range(self.n))

    def seed(self, labels: tuple[int, ...]) -> np.ndarray:
        labels = self.labels(labels)
        # Permutation enumeration starts with the identity.
        return tensor_product(self.candidate_local[i][0] for i in labels)

    def frame_mean(self, labels: tuple[int, ...]) -> float:
        """Exact character-theoretic mean shared by all isotypic sectors."""
        labels = self.labels(labels)
        return self.n * prod(local_seed_trace_ratio(self.irreps[i]) for i in labels)

    def diagonal_action(self, labels: tuple[int, ...]) -> tuple[np.ndarray, ...]:
        labels = self.labels(labels)
        return tuple(tensor_product(self.diagonal_local[i][s] for i in labels)
                     for s in range(self.n))

    def isotypic_projectors(self, labels: tuple[int, ...],
                            actions: tuple[np.ndarray, ...] | None = None) -> tuple[np.ndarray, ...]:
        """P_nu=(d_nu/N)sum_s chi_nu(s)^* U_s, with real S_m characters."""
        labels = self.labels(labels)
        actions = self.diagonal_action(labels) if actions is None else actions
        return tuple(dimension(shape) / self.n * sum(character * u for character, u in zip(chars, actions))
                     for shape, chars in zip(self.shapes, self.characters))


def local_seed_trace_ratio(irrep) -> float:
    """Tr[R(k_s)P_e]/Tr[R(k_s)] as a polynomial identity, even at zero traces."""
    return (1 + irrep.sign / dimension(irrep.left)) / 2 if irrep.sign else 0.5


def _positive_spectrum(matrix: np.ndarray, tolerance: float) -> tuple[np.ndarray, np.ndarray]:
    values = eigh((matrix + matrix.T) / 2, eigvals_only=True, check_finite=False, driver="evr")
    threshold = tolerance * max(1.0, float(values[-1]))
    if values[0] < -10 * threshold:
        raise ArithmeticError("frame has a significantly negative eigenvalue")
    return values, values > threshold


def _block_stats(factory: CovariantBlocks, labels: tuple[int, ...], tolerance: float) -> dict:
    labels = factory.labels(labels)
    copies = len(labels)
    a = factory.frame(labels)
    seed = factory.seed(labels)
    actions = factory.diagonal_action(labels)
    projectors = factory.isotypic_projectors(labels, actions)
    d = len(a)
    factor = 2 ** copies / factory.n
    threshold = 1 / factor
    analytic_mean = factory.frame_mean(labels)
    values, positive = _positive_spectrum(a, tolerance)
    trace = float(np.trace(a))
    sectors = []
    for shape, p in zip(factory.shapes, projectors):
        p_values, vectors = eigh((p + p.T) / 2, check_finite=False, driver="evr")
        basis = vectors[:, p_values > 0.5]
        sector_dimension = basis.shape[1]
        if sector_dimension == 0:
            continue
        degree = dimension(shape)
        if sector_dimension % degree:
            raise ArithmeticError("isotypic dimension is not divisible by irrep degree")
        restricted = basis.T @ a @ basis
        eigenvalues, supported = _positive_spectrum(restricted, tolerance)
        rank = int(np.count_nonzero(supported))
        if rank % degree:
            raise ArithmeticError("isotypic frame rank is not divisible by irrep degree")
        mean = float(np.trace(restricted)) / sector_dimension
        nonscalar = float(np.linalg.norm(restricted - mean * np.eye(sector_dimension), "fro"))
        is_scalar = nonscalar <= tolerance * max(1.0, float(np.linalg.norm(restricted, "fro")))
        likelihood = factor * eigenvalues
        sector_trace = float(np.sum(eigenvalues))
        crossing = eigenvalues[0] < threshold - tolerance and eigenvalues[-1] > threshold + tolerance
        sectors.append(dict(shape=shape, irrep_degree=degree, isotypic_dimension=sector_dimension,
                            multiplicity_dimension=sector_dimension // degree,
                            frame_rank=rank, multiplicity_frame_rank=rank // degree,
                            frame_trace=sector_trace, frame_scalar_mean=mean,
                            frame_mean_formula_error=abs(mean - analytic_mean),
                            is_scalar=is_scalar, nonscalar_frobenius=nonscalar,
                            partial_support=0 < rank < sector_dimension,
                            crosses_helstrom_threshold=bool(crossing),
                            frame_eigenvalues=eigenvalues.tolist(),
                            frame_min_eigenvalue=float(eigenvalues[0]),
                            frame_max_eigenvalue=float(eigenvalues[-1]),
                            full_helstrom_absolute_trace=float(np.sum(np.abs(likelihood - 1))),
                            labels_helstrom_absolute_trace=abs(factor * sector_trace - sector_dimension)))
    twirl = sum(u @ seed @ u.T for u in actions)
    return dict(labels=labels, dimension=d, copies=copies, frame_trace=trace,
                frame_rank=int(np.count_nonzero(positive)),
                seed_projector_rank=round(float(np.trace(seed))),
                twirl_rank_upper_bound=min(d, factory.n * round(float(np.trace(seed)))),
                analytic_frame_scalar_mean=analytic_mean,
                max_sector_frame_mean_formula_error=max(s["frame_mean_formula_error"] for s in sectors),
                frame_min_positive_eigenvalue=float(values[positive][0]) if np.any(positive) else None,
                frame_max_eigenvalue=float(values[-1]), helstrom_frame_threshold=threshold,
                full_helstrom_absolute_trace=float(np.sum(np.abs(factor * values - 1))),
                local_labels_helstrom_absolute_trace=abs(factor * trace - d),
                joint_labels_helstrom_absolute_trace=sum(s["labels_helstrom_absolute_trace"] for s in sectors),
                twirl_residual_frobenius=float(np.linalg.norm(a - twirl, "fro")),
                max_covariance_commutator_frobenius=max(float(np.linalg.norm(a @ u - u @ a, "fro")) for u in actions),
                isotypic_completeness_frobenius=float(np.linalg.norm(sum(projectors) - np.eye(d), "fro")),
                max_isotypic_idempotence_frobenius=max(float(np.linalg.norm(p @ p - p, "fro")) for p in projectors),
                sectors=sectors)


def analyze_block(m: int, labels: tuple[int, ...], *, max_block_dimension: int = 512,
                  spectral_tolerance: float = 1e-11) -> dict:
    """Detailed block witness, including all numerical sector eigenvalues."""
    _tolerance(spectral_tolerance)
    factory = CovariantBlocks(m, max_block_dimension=max_block_dimension)
    return _block_stats(factory, labels, spectral_tolerance)


def analyze(m: int, copies: int, *, max_block_dimension: int = 512,
            max_matrix_entries: int = 8_000_000, max_label_multisets: int = 100_000,
            spectral_tolerance: float = 1e-11) -> dict:
    """Exhaustive three-way information comparison, with no omitted sectors."""
    _positive_integer(copies, "copies")
    _positive_integer(max_label_multisets, "max_label_multisets")
    _tolerance(spectral_tolerance)
    factory = CovariantBlocks(m, max_block_dimension=max_block_dimension,
                              max_matrix_entries=max_matrix_entries)
    count = len(factory.irreps)
    largest_label = max(range(count), key=lambda i: factory.irreps[i].degree)
    factory.labels((largest_label,) * copies)
    multisets = comb(count + copies - 1, copies)
    if multisets > max_label_multisets:
        raise ValueError("complete label enumeration exceeds count guard; no sectors dropped")
    ambient = factory.group_order ** copies
    candidate_rank = ambient // 2 ** copies
    totals = dict(covered_dimension=0, frame_rank=0, frame_trace=0.0,
                  full_absolute=0.0, local_absolute=0.0, joint_absolute=0.0,
                  local_zero_rank=0, joint_zero_rank=0, nonscalar_null_dimension=0,
                  nonscalar_frame_trace=0.0, crossing_null_dimension=0, partial_support_null_dimension=0,
                  max_multiplicity_dimension=0, nonscalar_sector_blocks=0, crossing_sector_blocks=0,
                  max_sector_frame_mean_formula_error=0.0,
                  max_twirl_residual_frobenius=0.0, max_covariance_commutator_frobenius=0.0,
                  max_isotypic_completeness_frobenius=0.0, max_isotypic_idempotence_frobenius=0.0)
    first_nonscalar = None
    first_crossing = None
    for labels in combinations_with_replacement(range(count), copies):
        block = _block_stats(factory, labels, spectral_tolerance)
        orbit = factorial(copies) // prod(factorial(c) for c in Counter(labels).values())
        weight = orbit * block["dimension"]
        totals["covered_dimension"] += weight * block["dimension"]
        totals["frame_rank"] += weight * block["frame_rank"]
        totals["frame_trace"] += weight * block["frame_trace"]
        totals["full_absolute"] += weight * block["full_helstrom_absolute_trace"]
        totals["local_absolute"] += weight * block["local_labels_helstrom_absolute_trace"]
        totals["joint_absolute"] += weight * block["joint_labels_helstrom_absolute_trace"]
        if block["frame_rank"] == 0:
            totals["local_zero_rank"] += weight * block["dimension"]
        for source, target in (("twirl_residual_frobenius", "max_twirl_residual_frobenius"),
                               ("max_covariance_commutator_frobenius", "max_covariance_commutator_frobenius"),
                               ("isotypic_completeness_frobenius", "max_isotypic_completeness_frobenius"),
                               ("max_isotypic_idempotence_frobenius", "max_isotypic_idempotence_frobenius"),
                               ("max_sector_frame_mean_formula_error", "max_sector_frame_mean_formula_error")):
            totals[target] = max(totals[target], block[source])
        for sector in block["sectors"]:
            totals["max_multiplicity_dimension"] = max(totals["max_multiplicity_dimension"], sector["multiplicity_dimension"])
            if sector["frame_rank"] == 0:
                totals["joint_zero_rank"] += weight * sector["isotypic_dimension"]
            if not sector["is_scalar"]:
                totals["nonscalar_sector_blocks"] += 1
                totals["nonscalar_null_dimension"] += weight * sector["isotypic_dimension"]
                totals["nonscalar_frame_trace"] += weight * sector["frame_trace"]
                if first_nonscalar is None:
                    first_nonscalar = dict(labels=labels, **sector)
            if sector["crosses_helstrom_threshold"]:
                totals["crossing_sector_blocks"] += 1
                totals["crossing_null_dimension"] += weight * sector["isotypic_dimension"]
                if first_crossing is None:
                    first_crossing = dict(labels=labels, **sector)
            if sector["partial_support"]:
                totals["partial_support_null_dimension"] += weight * sector["isotypic_dimension"]
    if totals["covered_dimension"] != ambient:
        raise ArithmeticError("Fourier coverage is incomplete")
    full = 0.5 + totals["full_absolute"] / (4 * ambient)
    local = 0.5 + totals["local_absolute"] / (4 * ambient)
    joint = 0.5 + totals["joint_absolute"] / (4 * ambient)
    return dict(m=m, copies=copies, candidate_count=factory.n, group_order=factory.group_order,
                ambient_dimension=ambient, fourier_irrep_count=count, label_multisets=multisets,
                ordered_irrep_tuples=count ** copies, complete_fourier_coverage=True,
                covered_dimension_fraction=totals["covered_dimension"] / ambient,
                mixture_trace_error=abs(totals["frame_trace"] / (factory.n * candidate_rank) - 1),
                full_helstrom_success=full, local_labels_helstrom_success=local,
                local_and_diagonal_labels_helstrom_success=joint,
                gain_from_diagonal_label=joint - local, remaining_multiplicity_gain=full - joint,
                fraction_full_advantage_retained_by_local_labels=(local - 0.5) / (full - 0.5),
                fraction_full_advantage_retained_by_joint_labels=(joint - 0.5) / (full - 0.5),
                frame_rank=totals["frame_rank"], frame_kernel_fraction=1 - totals["frame_rank"] / ambient,
                local_labels_null_detection_probability=totals["local_zero_rank"] / ambient,
                local_labels_null_detection_formula=1 - (1 - (2 if m >= 2 else 1) / factory.group_order) ** copies,
                joint_labels_null_detection_probability=totals["joint_zero_rank"] / ambient,
                null_mass_in_nonscalar_sectors=totals["nonscalar_null_dimension"] / ambient,
                nontrivial_mass_in_nonscalar_sectors=totals["nonscalar_frame_trace"] / (factory.n * candidate_rank),
                null_mass_in_threshold_crossing_sectors=totals["crossing_null_dimension"] / ambient,
                null_mass_in_partial_support_sectors=totals["partial_support_null_dimension"] / ambient,
                max_multiplicity_dimension=totals["max_multiplicity_dimension"],
                nonscalar_sector_blocks=totals["nonscalar_sector_blocks"],
                crossing_sector_blocks=totals["crossing_sector_blocks"],
                max_twirl_residual_frobenius=totals["max_twirl_residual_frobenius"],
                max_covariance_commutator_frobenius=totals["max_covariance_commutator_frobenius"],
                max_isotypic_completeness_frobenius=totals["max_isotypic_completeness_frobenius"],
                max_isotypic_idempotence_frobenius=totals["max_isotypic_idempotence_frobenius"],
                max_sector_frame_mean_formula_error=totals["max_sector_frame_mean_formula_error"],
                first_nonscalar_witness=first_nonscalar, first_threshold_crossing_witness=first_crossing,
                spectral_tolerance=spectral_tolerance,
                warning="Dense floating-point audit only; no efficient joint-label or multiplicity measurement is proved.")


def dense_reference(m: int, copies: int, *, max_dimension: int = 512,
                    max_matrix_entries: int = 8_000_000, spectral_tolerance: float = 1e-11) -> dict:
    """Independent full regular representation, including central label projectors."""
    for name, value in (("m", m), ("copies", copies), ("max_dimension", max_dimension),
                        ("max_matrix_entries", max_matrix_entries)):
        _positive_integer(value, name)
    _tolerance(spectral_tolerance)
    n = factorial(m)
    g = 2 * n ** 2
    d = g ** copies
    if d > max_dimension:
        raise ValueError("full regular matrix exceeds dimension guard")
    if g ** 3 + (len(partitions(m)) + 8) * d ** 2 > max_matrix_entries:
        raise ValueError("full regular matrices exceed matrix entry guard")
    elements = group_elements(m)
    matrices = tuple(regular_matrix(m, element) for element in elements)
    local = tuple(irrep.degree / g * sum(float(np.trace(irrep.matrix(element))) * matrix
                                         for element, matrix in zip(elements, matrices))
                  for irrep in wreath_irreps(m))
    identity = tuple(range(1, m + 1))
    perms = tuple(permutations(identity))
    actions = tuple(tensor_product([regular_matrix(m, (s, identity, 0))] * copies) for s in perms)
    diagonal = tuple(dimension(shape) / n * sum(float(np.trace(representation(shape, s))) * u
                                                for s, u in zip(perms, actions)) for shape in partitions(m))
    candidates = tuple((np.eye(g) + regular_matrix(m, h)) / 2 for h in hidden_involutions(m))
    a = sum(tensor_product([p] * copies) for p in candidates)
    eigenvalues, supported = _positive_spectrum(a, spectral_tolerance)
    factor = 2 ** copies / n
    local_absolute = 0.0
    joint_absolute = 0.0
    local_zero_rank = 0
    joint_zero_rank = 0
    for labels in product(range(len(local)), repeat=copies):
        p = tensor_product(local[i] for i in labels)
        rank = round(float(np.trace(p)))
        trace = float(np.sum(p * a.T))
        local_absolute += abs(factor * trace - rank)
        if abs(trace) <= spectral_tolerance:
            local_zero_rank += rank
        for k in diagonal:
            joint = p @ k
            rank_joint = round(float(np.trace(joint)))
            trace_joint = float(np.sum(joint * a.T))
            joint_absolute += abs(factor * trace_joint - rank_joint)
            if abs(trace_joint) <= spectral_tolerance:
                joint_zero_rank += rank_joint
    return dict(full_helstrom_success=0.5 + float(np.sum(np.abs(factor * eigenvalues - 1))) / (4 * d),
                local_labels_helstrom_success=0.5 + local_absolute / (4 * d),
                local_and_diagonal_labels_helstrom_success=0.5 + joint_absolute / (4 * d),
                frame_rank=int(np.count_nonzero(supported)),
                local_labels_null_detection_probability=local_zero_rank / d,
                joint_labels_null_detection_probability=joint_zero_rank / d)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, default=3)
    parser.add_argument("--copies", type=int, default=3)
    parser.add_argument("--max-block-dimension", type=int, default=512)
    args = parser.parse_args()
    print(json.dumps(analyze(args.m, args.copies, max_block_dimension=args.max_block_dimension), indent=2))


if __name__ == "__main__":
    main()
