# Branching matrices in the Young QFT

The [direct-induction proof](../paper.tex) bypasses local A-matrix synthesis.
The [streaming proof](../subcubic-qft-theorem.tex) uses coherent overlap
encoding. Both approaches benefit from a small independent reference for
branching amplitudes.

## Reference calculation

For a partition with $k$ addable cells, order addable contents $x$ and
removable contents $y$ from largest to smallest. They interlace. The
branching matrix has a positive first column and a scaled Cauchy tail

$$
A_{i0}=\alpha_i,\qquad
A_{i,j+1}=\frac{\alpha_i\beta_j}{x_i-y_j}.
$$

[The constructors](../src/fourier/amatrix.py) compute the entries from
tableau counts or directly from contents. The [tests](../tests/test_amatrix.py)
compare the two routes. [Streaming induction](../experiments/streaming_induction.py),
[Pieri strips](../experiments/pieri_stream.py), [exterior windows](../experiments/exterior_window.py)
and [local circuits](../experiments/local_circuits.py) use the content formula.

The [structured factorizations](../src/fourier/structured.py) include
the arrowhead, Jacobi and Cayley constructions. For restricted families,
see the [staircase lift](../src/fourier/staircase_lift.py),
[projective transport](../src/fourier/projective_transport.py) and
[rectangular staircase checks](../experiments/rectangular_staircase_probe.py).
The [two-qubit invariants](../src/fourier/weyl.py) and
[Qiskit circuits](../src/fourier/circuits.py) have separate tests.

## Exact parity split

When both lists are symmetric about the same center, reversing the rows
has the same effect as fixing the first column and reversing and negating
the remaining columns. Pairwise $\pi/4$ rotations diagonalize the two
reversals. The [implementation](../src/fourier/structured.py) then factors
two orthogonal blocks of sizes $p=\lceil k/2\rceil$ and $q=\lfloor k/2\rfloor$.
Including the basis changes, dense elimination uses

$$
k-1+\binom{p}{2}+\binom{q}{2}=k^2/4+O(k)
$$

plane rotations, asymptotically half the generic dense count. This covers
staircases and self-conjugate diagrams. The [exact four-dimensional check](../tests/test_structured.py)
also gives a five-rotation staircase circuit with a diagonal sign.
The optimal exact count for general contents remains open.

## A counterexample to recursive cosine–sine decomposition

If a block is itself an A-matrix, dividing its positive column by each
other column gives entries $(x_i-y_j)/\beta_j$. Subtracting the first
row leaves a rank-one matrix. Column signs and permutations preserve
this necessary condition when the candidate first column is chosen
accordingly. The [numerical regression](../tests/test_decompositions.py)
checks the four blocks of the standard half split for the eight-addable
staircase. All four fail. This rules out relying on closure under that split.

## Approximate rotations and coherent cost

- [ULV elimination](../ulv-note.md) uses low numerical ranks to reduce
  rotation counts at a chosen truncation threshold. The [proof draft](../ulv-proof.md)
  describes the error accounting. The measurements count plane rotations
  and exclude coherent angle generation.
- [Whole-group compression](../experiments/ulv_core_transforms.py) and
  [sequential elimination](../experiments/quasiseparable_core.py) use
  different schedules. See the [replay checks](../tests/test_core_transforms.py)
  and [recorded sequential counts](../data/quasiseparable_core.csv).
- [Balanced overlap encoding](../NEW_METHODS.md#10-general-balanced-overlap-encoding-why-the-total-can-be-near-linear)
  addresses input-dependent preparation and uncomputation in the streaming
  argument. [Dense checks](../experiments/coherent_overlap_encoding.py)
  test the identity. [Interval arithmetic](../experiments/certified_multipole.py)
  checks the numerical ingredients. A complete fast implementation remains open.

Run the focused checks from the repository root.

```sh
uv run --locked python -m pytest -q tests/test_amatrix.py tests/test_structured.py \
  tests/test_decompositions.py tests/test_coherent_overlap_encoding.py \
  tests/test_log_weight_multipole.py tests/test_certified_multipole.py \
  tests/test_precision_budget.py tests/test_streaming_induction.py \
  tests/test_circuits.py tests/test_core_transforms.py tests/test_weyl.py \
  tests/test_projective_transport.py tests/test_staircase_lift.py \
  tests/test_rectangular_staircase_probe.py tests/test_hilbert_block_encoding.py \
  tests/test_structured_qr_probe.py
```
