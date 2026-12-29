"""Shared-flip compression of product-group hidden-subgroup measurements.

Dense classical reference, NOT an efficient circuit implementation.  Write
H=A x B, A=S_a, B=S_b.  In active/passive coordinates a hidden involution
acts as X tensor U_s tensor V_t, with U_s,V_t Hermitian involutions.  Let
V copy each flip into two registers, preserving the local pair registers.
For q=2^k, V^dagger(Q_s^A tensor Q_t^B)V=Q_(s,t)^H/q.  Thus
A_H=q V^dagger(A_A tensor A_B)V, and its support equals that of
C=V^dagger(P_A tensor P_B)V, where P_A,P_B are the local frame supports.
C need not itself be a projector; this compression can carry a cost.

Importantly P_A<=A_A is false for noncommuting candidates.  We explicitly
test, rather than assume, C<=A_H/q.  A valid mixed-input identity is
p=(1/q)sum_x a_x b_x, where a_x=Tr(Q_s^A Z^x P_A Z^x)/r_A.  Since
0<=a_x<=1, a_0=1, sum_x a_x=rank(P_A)/r_A<=|A|, one obtains
1/q<=p<=min(rank(P_A)/r_A,rank(P_B)/r_B)/q<=min(|A|,|B|)/q.
This bound concerns this normalized compression, not all product-group
algorithms or coherent implementations using different access primitives.

Exact Fourier-block coverage uses the pair-register representation of the
wreath group.  Its multiplicities are d_lambda*d_mu off diagonal and
d_lambda(d_lambda+sign)/2 on diagonal.  Register-permutation orbits are used
only for permutation-invariant aggregate statistics.  The a_x profiles are
computed using all ordered local labels, avoiding invalid orbit averaging.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from itertools import combinations_with_replacement, permutations, product
import json
from math import comb, factorial, prod

import numpy as np
from scipy.linalg import eigh

from experiments.alternative_qft_probe import dimension
from .pgm_probe import (compose, hidden_involutions, inverse, tensor_product,
                          wreath_irreps, group_elements, regular_matrix)

FLIP = np.array([[0.0, 1.0], [1.0, 0.0]])


def _integer(value, name):
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _tolerance(value):
    if not np.isfinite(value) or not 0 < value < 1e-3:
        raise ValueError("spectral_tolerance must lie strictly between 0 and 1e-3")


@dataclass(frozen=True)
class PairBlock:
    wreath_label: int
    irrep: object
    multiplicity: int

    @property
    def degree(self):
        return self.irrep.degree


def pair_blocks(m: int) -> tuple[PairBlock, ...]:
    _integer(m, "m")
    blocks = []
    for label, irrep in enumerate(wreath_irreps(m)):
        d, e = dimension(irrep.left), dimension(irrep.right)
        multiplicity = d * e if not irrep.sign else d * (d + irrep.sign) // 2
        if multiplicity:
            blocks.append(PairBlock(label, irrep, multiplicity))
    assert sum(b.multiplicity * b.degree for b in blocks) == factorial(m) ** 2
    return tuple(blocks)


def _support(matrix, tolerance):
    values, vectors = eigh((matrix + matrix.T) / 2, check_finite=False, driver="evr")
    cutoff = tolerance * max(1, float(values[-1]))
    if values[0] < -10 * cutoff:
        raise ArithmeticError("positive operator has a significantly negative eigenvalue")
    positive = values > cutoff
    return values, positive, vectors[:, positive] @ vectors[:, positive].T


class LocalFrames:
    def __init__(self, m, max_dimension=512, tolerance=1e-11):
        _integer(m, "m")
        _integer(max_dimension, "max_dimension")
        _tolerance(tolerance)
        self.m, self.n = m, factorial(m)
        self.blocks = pair_blocks(m)
        self.max_dimension, self.tolerance = max_dimension, tolerance
        if self.n * sum(block.degree ** 2 for block in self.blocks) > 8_000_000:
            raise ValueError("local hidden-involution cache exceeds entry guard")
        self.local = tuple(tuple(block.irrep.matrix(h) for h in hidden_involutions(m))
                           for block in self.blocks)
        self.cache = {}
        self.cache_entries = 0

    def get(self, labels):
        labels = tuple(labels)
        if not labels or any(not isinstance(i, int) or isinstance(i, bool)
                             or not 0 <= i < len(self.blocks) for i in labels):
            raise ValueError("labels must be nonempty valid pair-block indices")
        if labels not in self.cache:
            degrees = tuple(self.blocks[i].degree for i in labels)
            size = prod(2 * d for d in degrees)
            if size > self.max_dimension:
                raise ValueError("local Fourier block exceeds dimension guard")
            entries = (self.n + 2) * size ** 2
            if self.cache_entries + entries > 8_000_000:
                raise ValueError("local frame cache exceeds entry guard; no sectors dropped")
            candidates = tuple(tensor_product((np.eye(2 * d) + np.kron(FLIP, self.local[i][s])) / 2
                                               for i, d in zip(labels, degrees)) for s in range(self.n))
            frame = sum(candidates)
            values, positive, support = _support(frame, self.tolerance)
            self.cache[labels] = dict(labels=labels, degrees=degrees, candidates=candidates,
                                      frame=frame, support=support, eigenvalues=values,
                                      rank=int(np.count_nonzero(positive)),
                                      min_positive=float(values[positive][0]))
            self.cache_entries += entries
        return self.cache[labels]


def copy_indices(degrees_a, degrees_b):
    """Indices of V|c,a,b>=|c,a>_A|c,b>_B, all registers interleaved."""
    if len(degrees_a) != len(degrees_b) or not degrees_a:
        raise ValueError("local degree lists must have equal positive length")
    first, second = [], []
    for coordinates in product(*(product(range(2), range(a), range(b))
                                 for a, b in zip(degrees_a, degrees_b))):
        ia = ib = 0
        for (c, a, b), da, db in zip(coordinates, degrees_a, degrees_b):
            ia = ia * 2 * da + c * da + a
            ib = ib * 2 * db + c * db + b
        first.append(ia)
        second.append(ib)
    return np.array(first), np.array(second)


def _compress(a, b, first, second):
    return a[first[:, None], first[None, :]] * b[second[:, None], second[None, :]]


def _block(factory_a, factory_b, labels_a, labels_b):
    a, b = factory_a.get(labels_a), factory_b.get(labels_b)
    da, db = a["degrees"], b["degrees"]
    first, second = copy_indices(da, db)
    size = len(first)
    if size > min(factory_a.max_dimension, factory_b.max_dimension):
        raise ValueError("shared-flip Fourier block exceeds dimension guard")
    q = 2 ** len(da)
    c = _compress(a["support"], b["support"], first, second)
    frame = np.zeros((size, size))
    candidate_traces = []
    for s, t in product(range(factory_a.n), range(factory_b.n)):
        candidate = tensor_product((np.eye(2 * x * y) + np.kron(FLIP, np.kron(
            factory_a.local[ia][s], factory_b.local[ib][t]))) / 2
            for ia, ib, x, y in zip(labels_a, labels_b, da, db))
        frame += candidate
        candidate_traces.append(float(np.sum(candidate * c.T)))
    values, positive, support = _support(frame, factory_a.tolerance)
    cvalues, cpositive, csupport = _support(c, factory_a.tolerance)
    return dict(dimension=size, rank=int(np.count_nonzero(positive)),
                compression_rank=int(np.count_nonzero(cpositive)),
                support_error=float(np.linalg.norm(support - csupport, "fro")),
                frame_compression_error=float(np.linalg.norm(
                    frame - q * _compress(a["frame"], b["frame"], first, second), "fro")),
                compression_projector_defect=float(np.linalg.norm(c @ c - c, "fro")),
                compression_min_positive=float(cvalues[cpositive][0]),
                compression_max_eigenvalue=float(cvalues[-1]),
                raw_acceptance_trace=float(np.sum(frame * c.T)),
                candidate_acceptance_trace_spread=max(candidate_traces) - min(candidate_traces),
                proposed_loewner_bound_min_eigenvalue=float(eigh(frame / q - c, eigvals_only=True,
                                                               check_finite=False, driver="evr")[0]))


def analyze_block(m_a, m_b, labels_a, labels_b, *, max_dimension=512,
                  spectral_tolerance=1e-11):
    """Detailed witness; labels index pair_blocks(), not unfiltered wreath labels."""
    if len(labels_a) != len(labels_b):
        raise ValueError("both factors must use the same copy count")
    first = LocalFrames(m_a, max_dimension, spectral_tolerance)
    second = LocalFrames(m_b, max_dimension, spectral_tolerance)
    result = _block(first, second, tuple(labels_a), tuple(labels_b))
    result.update(m_a=m_a, m_b=m_b, labels_a=tuple(labels_a), labels_b=tuple(labels_b),
                  wreath_labels_a=tuple(first.blocks[i].wreath_label for i in labels_a),
                  wreath_labels_b=tuple(second.blocks[i].wreath_label for i in labels_b),
                  local_a_min_positive_eigenvalue=first.get(labels_a)["min_positive"],
                  local_b_min_positive_eigenvalue=second.get(labels_b)["min_positive"])
    return result


def _acceptance_profile(factory, copies, max_label_tuples):
    count = len(factory.blocks)
    if count ** copies > max_label_tuples:
        raise ValueError("ordered profile enumeration exceeds count guard")
    q = 2 ** copies
    candidate_rank = factory.n ** (2 * copies)
    profile = np.zeros(q)
    rank = 0
    minimum = float("inf")
    for labels in product(range(count), repeat=copies):
        block = factory.get(labels)
        weight = prod(factory.blocks[i].multiplicity for i in labels)
        rank += weight * block["rank"]
        minimum = min(minimum, block["min_positive"])
        flip_words = []
        for coordinates in product(*(product(range(2), range(d)) for d in block["degrees"])):
            flip_words.append(sum(c << i for i, (c, _) in enumerate(coordinates)))
        for x in range(q):
            signs = np.array([(-1) ** ((word & x).bit_count() % 2) for word in flip_words])
            conjugated = block["support"] * signs[:, None] * signs[None, :]
            profile[x] += weight * np.sum(block["candidates"][0] * conjugated.T) / candidate_rank
    return dict(acceptance_by_flip_mask=profile.tolist(), frame_rank=rank,
                candidate_rank=candidate_rank, rank_over_candidate_rank=rank / candidate_rank,
                min_positive_frame_eigenvalue=minimum,
                profile_sum_error=abs(float(np.sum(profile)) - rank / candidate_rank))


def analyze(m_a: int, m_b: int, copies: int, *, max_dimension: int = 512,
            max_label_tuples: int = 100_000, spectral_tolerance: float = 1e-11) -> dict:
    _integer(copies, "copies")
    _integer(max_label_tuples, "max_label_tuples")
    first = LocalFrames(m_a, max_dimension, spectral_tolerance)
    second = LocalFrames(m_b, max_dimension, spectral_tolerance)
    types = tuple(product(range(len(first.blocks)), range(len(second.blocks))))
    largest = (2 * max(b.degree for b in first.blocks) * max(b.degree for b in second.blocks)) ** copies
    if largest > max_dimension:
        raise ValueError("largest shared block exceeds dimension guard; no sectors dropped")
    multisets = comb(len(types) + copies - 1, copies)
    if multisets > max_label_tuples:
        raise ValueError("complete block enumeration exceeds count guard; no sectors dropped")
    order = first.n * second.n
    q = 2 ** copies
    candidate_rank = order ** (2 * copies)
    ambient = q * candidate_rank
    covered = rank = compression_rank = 0
    raw_trace = 0.0
    maxima = dict(support_error=0.0, frame_compression_error=0.0,
                  candidate_acceptance_trace_spread=0.0, compression_projector_defect=0.0,
                  compression_max_eigenvalue=0.0)
    minimum = float("inf")
    loewner_min = float("inf")
    counterexample = None
    for labels in combinations_with_replacement(range(len(types)), copies):
        pairs = tuple(types[i] for i in labels)
        labels_a, labels_b = tuple(p[0] for p in pairs), tuple(p[1] for p in pairs)
        block = _block(first, second, labels_a, labels_b)
        orbit = factorial(copies) // prod(factorial(c) for c in Counter(labels).values())
        weight = orbit * prod(first.blocks[a].multiplicity * second.blocks[b].multiplicity for a, b in pairs)
        covered += weight * block["dimension"]
        rank += weight * block["rank"]
        compression_rank += weight * block["compression_rank"]
        raw_trace += weight * block["raw_acceptance_trace"]
        for key in maxima:
            maxima[key] = max(maxima[key], block[key])
        minimum = min(minimum, block["compression_min_positive"])
        loewner_min = min(loewner_min, block["proposed_loewner_bound_min_eigenvalue"])
        if counterexample is None and block["proposed_loewner_bound_min_eigenvalue"] < -1e-8:
            counterexample = dict(labels_a=labels_a, labels_b=labels_b, **block)
    if covered != ambient:
        raise ArithmeticError("incomplete Fourier coverage")
    profile_a = _acceptance_profile(first, copies, max_label_tuples)
    profile_b = _acceptance_profile(second, copies, max_label_tuples)
    formula = float(np.dot(profile_a["acceptance_by_flip_mask"], profile_b["acceptance_by_flip_mask"])) / q
    acceptance = raw_trace / (order * candidate_rank)
    return dict(m_a=m_a, m_b=m_b, copies=copies, candidate_count=order,
                ambient_dimension=ambient, complete_fourier_coverage=True,
                covered_dimension_fraction=covered / ambient, joint_label_multisets=multisets,
                frame_rank=rank, compression_rank=compression_rank,
                support_fraction=rank / ambient, raw_compression_acceptance=acceptance,
                profile_acceptance_formula=formula, profile_formula_error=abs(acceptance - formula),
                acceptance_lower_bound=1 / q,
                acceptance_rank_upper_bound=min(profile_a["rank_over_candidate_rank"],
                                                 profile_b["rank_over_candidate_rank"]) / q,
                acceptance_group_order_upper_bound=min(first.n, second.n) / q,
                compression_min_positive_eigenvalue=minimum,
                proposed_loewner_bound_min_eigenvalue=loewner_min,
                first_loewner_counterexample=counterexample,
                local_a=profile_a, local_b=profile_b,
                max_support_error=maxima["support_error"],
                max_frame_compression_error=maxima["frame_compression_error"],
                max_candidate_acceptance_trace_spread=maxima["candidate_acceptance_trace_spread"],
                max_compression_projector_defect=maxima["compression_projector_defect"],
                compression_max_eigenvalue=maxima["compression_max_eigenvalue"],
                spectral_tolerance=spectral_tolerance,
                warning="Dense audit of a particular normalized compression; no general efficient product-batch reflection or impossibility result.")


def pair_involution(m, s):
    """Independent regular pair action U_s|x,y>=|y s^-1,x s>."""
    group = tuple(permutations(range(1, m + 1)))
    pairs = tuple(product(group, repeat=2))
    lookup = {pair: i for i, pair in enumerate(pairs)}
    matrix = np.zeros((len(pairs), len(pairs)))
    for column, (x, y) in enumerate(pairs):
        matrix[lookup[(compose(y, inverse(s)), compose(x, s))], column] = 1
    return matrix


def dense_reference(m_a, m_b, copies, *, max_dimension=512, spectral_tolerance=1e-11):
    for name, value in (("m_a", m_a), ("m_b", m_b), ("copies", copies), ("max_dimension", max_dimension)):
        _integer(value, name)
    _tolerance(spectral_tolerance)
    n_a, n_b = factorial(m_a), factorial(m_b)
    da, db = n_a ** 2, n_b ** 2
    size = (2 * da * db) ** copies
    if size > max_dimension:
        raise ValueError("dense regular product exceeds dimension guard")
    ua = tuple(pair_involution(m_a, s) for s in permutations(range(1, m_a + 1)))
    ub = tuple(pair_involution(m_b, s) for s in permutations(range(1, m_b + 1)))
    aa = sum(tensor_product([(np.eye(2 * da) + np.kron(FLIP, u)) / 2] * copies) for u in ua)
    ab = sum(tensor_product([(np.eye(2 * db) + np.kron(FLIP, u)) / 2] * copies) for u in ub)
    _, _, pa = _support(aa, spectral_tolerance)
    _, _, pb = _support(ab, spectral_tolerance)
    ia, ib = copy_indices((da,) * copies, (db,) * copies)
    c = _compress(pa, pb, ia, ib)
    frame = sum(tensor_product([(np.eye(2 * da * db) + np.kron(FLIP, np.kron(u, v))) / 2] * copies)
                for u, v in product(ua, ub))
    _, positive, support = _support(frame, spectral_tolerance)
    _, cpositive, csupport = _support(c, spectral_tolerance)
    return dict(frame_rank=int(np.count_nonzero(positive)), compression_rank=int(np.count_nonzero(cpositive)),
                raw_compression_acceptance=float(np.sum(frame * c.T)) / (n_a * n_b * (da * db) ** copies),
                support_error=float(np.linalg.norm(support - csupport, "fro")),
                frame_compression_error=float(np.linalg.norm(frame - 2 ** copies * _compress(aa, ab, ia, ib), "fro")))


def subgroup_restriction_reference(m: int, subgroup_degree: int, *, max_dimension: int = 512) -> dict:
    """Exact decoder channel: discard coset labels, NOT internal data or flips.

    Split a=tau_A u,b=tau_B v with H=S_h.  Tracing only A,B sends rho_s
    to the H coset state when s lies in H, and to I/|H wr Z2| otherwise.
    We verify every s and every canonical gH after conjugation by U_g^dagger.
    The channel is not unitary and is not by itself a clean support reflector.
    """
    for name, value in (("m", m), ("subgroup_degree", subgroup_degree), ("max_dimension", max_dimension)):
        _integer(value, name)
    h = subgroup_degree
    if h > m:
        raise ValueError("subgroup_degree must not exceed m")
    n, order_h = factorial(m), factorial(h)
    ambient, target_dimension = 2 * n * n, 2 * order_h * order_h
    if ambient > max_dimension:
        raise ValueError("subgroup restriction exceeds dimension guard")
    identity = tuple(range(1, m + 1))
    group = tuple(permutations(identity))
    representatives = tuple(sorted({tuple(sorted(p[:h])) + p[h:] for p in group}))
    coset_pairs = tuple(product(representatives, repeat=2))
    coset_lookup = {key: i for i, key in enumerate(coset_pairs)}
    local_elements = group_elements(h)
    local_lookup = {key: i for i, key in enumerate(local_elements)}
    change = np.zeros((ambient, ambient))
    for column, (a, b, c) in enumerate(group_elements(m)):
        ta, tb = tuple(sorted(a[:h])) + a[h:], tuple(sorted(b[:h])) + b[h:]
        ua, ub = compose(inverse(ta), a)[:h], compose(inverse(tb), b)[:h]
        row = coset_lookup[(ta, tb)] * target_dimension + local_lookup[(ua, ub, c)]
        change[row, column] = 1
    maximally_mixed = np.eye(target_dimension) / target_dimension
    inside_error = outside_error = factorization_error = trace_error = 0.0
    inside_count = outside_count = 0
    for representative in representatives:
        action = regular_matrix(m, (representative, identity, 0))
        for s, hidden in zip(group, hidden_involutions(m)):
            state = (np.eye(ambient) + regular_matrix(m, hidden)) / ambient
            encoded = change @ (action.T @ state @ action) @ change.T
            arranged = encoded.reshape(len(coset_pairs), target_dimension, len(coset_pairs), target_dimension)
            reduced = np.einsum("aiaj->ij", arranged)
            shifted = compose(inverse(representative), s)
            inside = shifted[h:] == identity[h:]
            if inside:
                local_s = shifted[:h]
                expected = (np.eye(target_dimension) + regular_matrix(h, (local_s, inverse(local_s), 1))) / target_dimension
                inside_error = max(inside_error, float(np.linalg.norm(reduced - expected, "fro")))
                product_state = np.kron(np.eye(len(coset_pairs)) / len(coset_pairs), expected)
                factorization_error = max(factorization_error, float(np.linalg.norm(encoded - product_state, "fro")))
                inside_count += 1
            else:
                outside_error = max(outside_error, float(np.linalg.norm(reduced - maximally_mixed, "fro")))
                outside_count += 1
            trace_error = max(trace_error, abs(float(np.trace(reduced)) - 1))
    return dict(m=m, subgroup_degree=h, source_dimension=ambient, target_dimension=target_dimension,
                coset_pair_dimension=len(coset_pairs), tested_representatives=len(representatives),
                inside_cases=inside_count, outside_cases=outside_count,
                coordinate_orthogonality_error=float(np.linalg.norm(change @ change.T - np.eye(ambient), "fro")),
                inside_coset_state_error=inside_error, outside_maximally_mixed_error=outside_error,
                inside_spectator_factorization_error=factorization_error, trace_error=trace_error,
                warning="Discarding spectator coset labels is a channel, not a coherent image reflection.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m-a", type=int, default=3)
    parser.add_argument("--m-b", type=int, default=2)
    parser.add_argument("--copies", type=int, default=2)
    args = parser.parse_args()
    print(json.dumps(analyze(args.m_a, args.m_b, args.copies), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
