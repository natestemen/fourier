"""Dense checks of subgroup-erasure images and stage-reflection leakage.

This verifies matrices, not an efficient general image-reflection circuit.
For H=S_h in S_m, S_H retains zH while erasing the within-coset anchor.
Two explicit orthogonal changes of coordinates reduce S_H to independent
spectator cosets times full S_h erasure factors for the Young restrictions
of the selected S_m irrep.  The output change includes rho(tau_z)^dagger;
omitting this representation-index gauge gives the wrong normal form.

The adjacent-stage merge E_j satisfies S_j=E_j S_{j-1}, E_j E_j^dagger=jI.
F_j=E_j^dagger E_j/j is the simple erasure-success projector.  In general
F_j does not preserve im(S_{j-1}); near-isometry of S_{j-1} does not fix this.
The commutator and leakage below test this particular flag-only shortcut,
not a lower bound against all quantum algorithms or other image reflectors.

All ranks and residuals are floating-point diagnostics.  Allocation guards
limit every dense matrix axis, as well as the parent regular-space dimension.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import permutations, product
import json
from math import factorial

import numpy as np
from scipy.linalg import svd

from experiments.alternative_qft_probe import (dimension, partitions, representation,
                                    shape_from_word, tableaux)
from .pgm_probe import compose, group_elements, inverse
from .relative_coordinates import erasure_factor, to_relative


def _positive_integer(value: int, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _validate(m: int, copies: int, shape: tuple[int, ...], degree: int,
              max_dimension: int) -> tuple[int, int, int, int]:
    for name, value in (("m", m), ("copies", copies), ("subgroup_degree", degree),
                        ("max_dimension", max_dimension)):
        _positive_integer(value, name)
    if degree > m:
        raise ValueError("subgroup_degree must not exceed m")
    if shape not in partitions(m):
        raise ValueError("shape must be a partition of m")
    n, h, d, q = factorial(m), factorial(degree), dimension(shape), 2 ** copies
    ambient = (2 * n * n) ** copies
    rows = (n // h) * d * n ** (2 * copies - 1) * q
    columns = d * n ** (2 * copies)
    if max(ambient, rows, columns) > max_dimension:
        raise ValueError("dense image-reflection matrices exceed dimension guard")
    return n, h, d, q


def canonical_coset_representative(p: tuple[int, ...], degree: int) -> tuple[int, ...]:
    """Representative of p S_degree: sort its first degree images."""
    return tuple(sorted(p[:degree])) + p[degree:]


def _split(p: tuple[int, ...], degree: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    representative = canonical_coset_representative(p, degree)
    within = compose(inverse(representative), p)
    return representative[degree:], within[:degree]


def restriction_branches(shape: tuple[int, ...], degree: int) -> tuple[dict, ...]:
    """Young-tableau restriction paths, including repeated child shapes."""
    if shape not in partitions(sum(shape)) or not 1 <= degree <= sum(shape):
        raise ValueError("invalid shape or restriction degree")
    full_tableaux = tableaux(shape)
    keys = sorted(set((shape_from_word(word[:degree]), word[degree:]) for word in full_tableaux))
    result = []
    for child, suffix in keys:
        child_tableaux = tableaux(child)
        indices = tuple(full_tableaux.index(prefix + suffix) for prefix in child_tableaux)
        result.append(dict(shape=child, suffix=suffix, old_indices=indices,
                           degree=dimension(child)))
    return tuple(result)


@dataclass
class NormalFormMatrices:
    original: np.ndarray
    row_change: np.ndarray
    column_change: np.ndarray
    target: np.ndarray
    branches: tuple[dict, ...]
    spectator_count: int
    subgroup_degree: int


def normal_form_matrices(m: int, copies: int, shape: tuple[int, ...], subgroup_degree: int,
                         *, max_dimension: int = 1000) -> NormalFormMatrices:
    """Build L,C with L S_H C^T=I_spectator tensor direct_sum_branch S_(h,mu).

    Domain cosets are the 2t labels of the permutation pairs.  Output
    cosets are recovered without the erased anchor: tau_xi is the canonical
    representative of r_i tau_z H and tau_yi that of y_i H.  The internal
    relatives are tau_xi^-1 r_i tau_z; passive variables are tau_yi^-1 y_i.
    """
    h = subgroup_degree
    n, order_h, d, q = _validate(m, copies, shape, h, max_dimension)
    group = tuple(permutations(range(1, m + 1)))
    subgroup = tuple(permutations(range(1, h + 1)))
    cosets = tuple(sorted(set(z[h:] for z in group)))
    representatives = {tail: tuple(sorted(set(range(1, m + 1)) - set(tail))) + tail for tail in cosets}
    pairs = tuple(product(tuple(product(group, repeat=2)), repeat=copies))
    small_pairs = tuple(product(tuple(product(subgroup, repeat=2)), repeat=copies))
    small_pair_lookup = {pair: i for i, pair in enumerate(small_pairs)}
    invariants = tuple(sorted(set(to_relative(data)[1:] for data in product(group_elements(m), repeat=copies))))
    small_invariants = tuple(sorted(set(to_relative(data)[1:] for data in product(group_elements(h), repeat=copies))))
    small_invariant_lookup = {w: i for i, w in enumerate(small_invariants)}
    spectators = tuple(product(cosets, repeat=2 * copies))
    spectator_lookup = {key: i for i, key in enumerate(spectators)}
    branches = restriction_branches(shape, h)
    index_branch = {old: (b, new) for b, branch in enumerate(branches)
                    for new, old in enumerate(branch["old_indices"])}
    factors = tuple(erasure_factor(h, copies, branch["shape"], subgroup_degree=h,
                                   max_dimension=max_dimension) for branch in branches)
    row_offsets, column_offsets = [], []
    base_rows = base_columns = 0
    for factor in factors:
        row_offsets.append(base_rows)
        column_offsets.append(base_columns)
        base_rows += factor.shape[0]
        base_columns += factor.shape[1]
    base = np.zeros((base_rows, base_columns))
    for factor, row, column in zip(factors, row_offsets, column_offsets):
        base[row:row + factor.shape[0], column:column + factor.shape[1]] = factor
    target = np.kron(np.eye(len(spectators)), base)
    original = erasure_factor(m, copies, shape, subgroup_degree=h, max_dimension=max_dimension)
    if original.shape != target.shape:
        raise ArithmeticError("normal-form dimensions disagree")
    row_change = np.zeros((len(original), len(original)))
    column_change = np.zeros((original.shape[1], original.shape[1]))
    for alpha_index, alpha in enumerate(pairs):
        pieces = tuple(_split(p, h) for pair in alpha for p in pair)
        spectator = spectator_lookup[tuple(coset for coset, _ in pieces)]
        intrinsic = tuple((pieces[2 * i][1], pieces[2 * i + 1][1]) for i in range(copies))
        intrinsic_index = small_pair_lookup[intrinsic]
        for old_index in range(d):
            b, new_index = index_branch[old_index]
            row = (spectator * base_columns + column_offsets[b]
                   + intrinsic_index * branches[b]["degree"] + new_index)
            column_change[row, alpha_index * d + old_index] = 1
    for coset_index, tail in enumerate(cosets):
        tau_z = representatives[tail]
        gauge = representation(shape, tau_z).T
        for invariant_index, (relative, passive, bits) in enumerate(invariants):
            active_representatives = (tau_z,) + tuple(canonical_coset_representative(compose(r, tau_z), h)
                                                     for r in relative)
            passive_representatives = tuple(canonical_coset_representative(y, h) for y in passive)
            spectator_key = tuple(tau[h:] for i, bit in enumerate(bits) for tau in (
                (active_representatives[i], passive_representatives[i]) if not bit else
                (passive_representatives[i], active_representatives[i])))
            spectator = spectator_lookup[spectator_key]
            small_relative = tuple(compose(compose(inverse(tau_x), r), tau_z)[:h]
                                   for tau_x, r in zip(active_representatives[1:], relative))
            small_passive = tuple(compose(inverse(tau_y), y)[:h]
                                  for tau_y, y in zip(passive_representatives, passive))
            intrinsic_index = small_invariant_lookup[(small_relative, small_passive, bits)]
            for old_new_index in range(d):
                b, new_index = index_branch[old_new_index]
                row = (spectator * base_rows + row_offsets[b]
                       + new_index * len(small_invariants) + intrinsic_index)
                for old_index in range(d):
                    column = (coset_index * d + old_index) * len(invariants) + invariant_index
                    row_change[row, column] = gauge[old_new_index, old_index]
    return NormalFormMatrices(original, row_change, column_change, target, branches,
                              len(spectators), h)


def image_projector(matrix: np.ndarray, *, spectral_tolerance: float = 1e-11) -> tuple[np.ndarray, np.ndarray]:
    """Numerical support projector and retained singular values."""
    if not np.isfinite(spectral_tolerance) or not 0 < spectral_tolerance < 1e-3:
        raise ValueError("spectral_tolerance must lie strictly between 0 and 1e-3")
    vectors, values, _ = svd(matrix, full_matrices=False, check_finite=False, lapack_driver="gesdd")
    positive = values > spectral_tolerance * max(1, float(values[0]))
    return vectors[:, positive] @ vectors[:, positive].T, values[positive]


def erasure_stage(m: int, copies: int, shape: tuple[int, ...], stage: int,
                   *, max_dimension: int = 1000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return S_(j-1), S_j, and E_j; E_j merges exactly j fine cosets."""
    _validate(m, copies, shape, stage, max_dimension)
    if stage < 2:
        raise ValueError("stage must be between 2 and m")
    _validate(m, copies, shape, stage - 1, max_dimension)
    previous = erasure_factor(m, copies, shape, subgroup_degree=stage - 1,
                              max_dimension=max_dimension)
    following = erasure_factor(m, copies, shape, subgroup_degree=stage,
                               max_dimension=max_dimension)
    group = tuple(permutations(range(1, m + 1)))
    fine = tuple(sorted(set(z[stage - 1:] for z in group)))
    coarse = tuple(sorted(set(z[stage:] for z in group)))
    lookup = {tail: i for i, tail in enumerate(coarse)}
    merge = np.zeros((len(coarse), len(fine)))
    for column, tail in enumerate(fine):
        merge[lookup[tail[1:]], column] = 1
    return previous, following, np.kron(merge, np.eye(previous.shape[0] // len(fine)))


def analyze(m: int, copies: int, shape: tuple[int, ...], *, max_dimension: int = 1000,
            spectral_tolerance: float = 1e-11) -> dict:
    """Reproducible JSON-compatible audit of all chain subgroups and stages."""
    _validate(m, copies, shape, 1, max_dimension)
    if not np.isfinite(spectral_tolerance) or not 0 < spectral_tolerance < 1e-3:
        raise ValueError("spectral_tolerance must lie strictly between 0 and 1e-3")
    forms = []
    for h in range(1, m + 1):
        matrices = normal_form_matrices(m, copies, shape, h, max_dimension=max_dimension)
        s, left, right, target = matrices.original, matrices.row_change, matrices.column_change, matrices.target
        projector, singulars = image_projector(s, spectral_tolerance=spectral_tolerance)
        target_projector, target_singulars = image_projector(target, spectral_tolerance=spectral_tolerance)
        columns = s.shape[1]
        defect = float(np.sum((s.T @ s - np.eye(columns)) ** 2) / columns)
        forms.append(dict(subgroup_degree=h, subgroup_order=factorial(h), rows=s.shape[0], columns=columns,
                          spectator_coset_tuples=matrices.spectator_count,
                          restriction_branches=matrices.branches, image_rank=len(singulars),
                          row_orthogonality_error=float(np.linalg.norm(left @ left.T - np.eye(len(left)), "fro")),
                          column_orthogonality_error=float(np.linalg.norm(right @ right.T - np.eye(len(right)), "fro")),
                          factor_normal_form_error=float(np.linalg.norm(left @ s @ right.T - target, "fro")),
                          image_normal_form_error=float(np.linalg.norm(left @ projector @ left.T - target_projector, "fro")),
                          singular_spectrum_error=float(np.linalg.norm(singulars - target_singulars)),
                          projector_idempotence_error=float(np.linalg.norm(projector @ projector - projector, "fro")),
                          gram_mean_squared_defect=defect, gram_defect_formula=(factorial(h) - 1) / 2 ** copies,
                          min_positive_singular_value=float(singulars[-1]), max_singular_value=float(singulars[0])))
    stages = []
    for j in range(2, m + 1):
        previous, following, merge = erasure_stage(m, copies, shape, j, max_dimension=max_dimension)
        projector, singulars = image_projector(previous, spectral_tolerance=spectral_tolerance)
        flag = merge.T @ merge / j
        leakage = (np.eye(len(projector)) - projector) @ flag @ projector
        commutator = flag @ projector - projector @ flag
        # On an image vector, replacing its reflection by I produces this
        # leakage after the simple flag reflection I-2F.
        flag_reflection_leakage = (np.eye(len(projector)) - projector) @ (np.eye(len(projector)) - 2 * flag) @ projector
        stages.append(dict(stage=j, previous_rows=previous.shape[0], following_rows=following.shape[0],
                           previous_image_rank=len(singulars),
                           commutator_observable="F_j=E_j^dagger E_j/j",
                           stage_identity_error=float(np.linalg.norm(merge @ previous - following, "fro")),
                           merge_coisometry_error=float(np.linalg.norm(merge @ merge.T - j * np.eye(len(merge)), "fro")),
                           flag_projector_error=float(np.linalg.norm(flag @ flag - flag, "fro")),
                           previous_gram_mean_squared_defect=float(np.sum((previous.T @ previous - np.eye(previous.shape[1])) ** 2) / previous.shape[1]),
                           commutator_operator_norm=float(np.linalg.norm(commutator, 2)),
                           unnormalized_gram_commutator_operator_norm=float(j * np.linalg.norm(commutator, 2)),
                           commutator_frobenius_norm=float(np.linalg.norm(commutator, "fro")),
                           invariant_leakage_operator_norm=float(np.linalg.norm(leakage, 2)),
                           invariant_leakage_frobenius_norm=float(np.linalg.norm(leakage, "fro")),
                           flag_reflection_leakage_operator_norm=float(np.linalg.norm(flag_reflection_leakage, 2))))
    return dict(m=m, copies=copies, shape=shape, normal_forms=forms, stages=stages,
                spectral_tolerance=spectral_tolerance,
                warning="Dense floating-point checks only; normal-form reduction is not a general efficient subgroup-image reflector.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, default=3)
    parser.add_argument("--copies", type=int, default=1)
    parser.add_argument("--shape", type=int, nargs="+", default=[2, 1])
    parser.add_argument("--max-dimension", type=int, default=1000)
    args = parser.parse_args()
    print(json.dumps(analyze(args.m, args.copies, tuple(args.shape), max_dimension=args.max_dimension), indent=2))


if __name__ == "__main__":
    main()
