# fourier

## Current paper

[`paper.tex`](paper.tex) is the reader-facing research draft,
**A subcubic quantum Fourier transform for the symmetric group**
(Nate Stemen, IonQ). The [rendered PDF](output/pdf/paper.pdf) includes a
worked four-box induction example, three vector diagrams, the full proof,
and explicit coherent arithmetic and finite-gate resource accounting:
**O(n^(5/2) Λ^5) gates and O(n Λ^3) live qubits**, with
Λ = O(log(n+1) + log(1/ε)).

This paper consolidates the simpler direct-induction route; it does not
require a faster local A-matrix decomposition. The original
[`simple-qft-theorem.tex`](simple-qft-theorem.tex) is preserved as its
technical predecessor. The manuscript distinguishes full QFTs from character
transforms, qualifies the prior-work space comparison, and separates the
analytic theorem from the bounded-precision S₃ prototype.

The [source audit](data/paper_source_audit.json) records verified passages
and access limitations. The [internal review record](data/paper_review_audit.json)
records proof findings, responses, tests, and remaining limitations.
These are AI-assisted checks, not external human peer review or a novelty
certificate. Funding and competing-interest declarations still need author
confirmation before submission.

Build the PDF with `latexmk -pdf -outdir=output/pdf paper.tex`.
Run the tests with `.venv/bin/pytest -q` in the configured environment.

## Graph-isomorphism measurement investigation

**12 December 2026: the one-bit detector.** A [phase-readout reduction](gi-one-bit-detector.md)
turns any proposed joint detector into a sampler for the hidden swap,
without a block-destination search. This is a way to test designs; it
does not improve the proved runtime or supply a polynomial-time detector.
The [matched-edge experiment](gi-point-detector.md) gives a more local
target and a tight copy threshold for reading point images before decoding.
An explicit [coherent many-copy detector](gi-coherent-mask-detector.md)
has a nonzero signal from interfering different subset tests, but even
exponentially many parallel subsets do not give inverse-polynomial advantage
in this one-layer construction.

**Predict one matched pair before decoding the whole permutation.** We
now have three benchmarks for the same task (\(m\) vertices per half):

| Joint pair predictor | Supplied copies | Work for one output | Success above \(1/m\) |
|---|---:|---|---|
| [Pretty-good measurement on all copies](gi-edge-benchmark.md) | \(\lceil\log_2((m-1)!+1)\rceil\) | No polynomial circuit known here for these effects | At least \(1/(3m)\) for \(m\ge3\) |
| [Reuse the copies after each unsuccessful subset test](gi-edge-coupling.md) | \(\lceil\log_2(R+1)\rceil\) | \(R\,\mathrm{poly}(m,\log R)\) gates | For polynomial \(R\), nearly \(R\) times the one-filter bias; still factorially small |
| [Keep only two one-dimensional sectors](gi-edge-coupling.md#a-narrow-filter-reaches-inverse-polynomial-advantage-at-factorial-squared-cost) | \(O(m\log m)\) | \(((m-1)!)^2\,\mathrm{poly}(m)\) gates | At least \(1/(64m)\) ideally for \(m\ge5\); same order after gate synthesis |

There is a [scalable small-copy separation](gi-edge-hierarchy.md): the
polynomial-gate circuit with about \(5\log_2 m\) copies beats **every**
measurement on \(\lfloor\log_2 m\rfloor\) copies by an asymptotic factor
of at least \((1-o(1))m^2\) in excess accuracy. Both excess probabilities
are still factorially small.
The [collective filter](gi-edge-collective.md) gives an alternative circuit
baseline with square-root-factorial cost. The [point score itself](gi-edge-learning.md)
can be encoded efficiently even though reading it as a single normalized
number fails. The [physical encoder](gi-edge-score-encoder.md) shows
explicitly why a useful pair *conditional* on success can still be a poor
predictor. None of these results improves the single-exponential runtime
below. An efficient inverse-polynomial pair predictor would already suffice
for [full recovery by repeated sampling](gi-point-detector.md#a-weak-predictor-would-recover-the-whole-permutation-too).

**11 December 2026: single-exponential decoder.** On the specified
order-two promise in S_m wr Z₂, [§19 of the research note](gi-pgm-note.md#19-erasing-a-known-translation-label-a-single-exponential-recursion)
derives **(3√3/2)^(m+o(m)) elementary gates**, with quasipolynomially
many supplied mixed coset states and retained qubits, for constant-error
decision and permutation recovery. The local converter replaces its b!
amplification cost by a call to a smaller decoder to erase an internally
generated translation label. A cutoff tied to the original degree controls
the total sample count. This is an internally checked analytic upper
bound, not a polynomial-time algorithm, an improvement for explicit
input graphs, a compiled large-scale circuit, or a priority certificate.
The earlier checkpoints below document the route to this result.

[`gi-pgm-note.md`](gi-pgm-note.md) studies the pretty-good measurement for
the cross-half order-two hidden subgroups in S_m wreath Z_2, with m vertices
per graph. Polynomially many coset states suffice information-theoretically,
but amplifying the direct normalized candidate-projector block requires
**Ω(√(m!)) polynomial degree** at constant identification success. A related
restricted obstruction applies to polynomial decision filters of the
normalized frame. These are **access-model obstructions, not general lower
bounds for graph isomorphism**.

The useful spectral bulk has bounded condition number at fixed error,
leaving efficient access to that bulk as a more precise open target.
The note includes proofs, prior-work attribution, a separate binary
decision formulation, and numerical checks from
[`experiments/gi_pgm_probe.py`](experiments/gi_pgm_probe.py), with results in
[`data/gi_pgm_audit.json`](data/gi_pgm_audit.json). The probe exhausts the
Fourier blocks of its small instances; it is not an efficient quantum
implementation. This investigation does not change the QFT paper's claim.

Decision-only follow-up: an explicit randomized two-projector circuit now
achieves error ε using **O(√(m!) log(1/ε)) candidate-stack calls**, polynomially
many coset states, and no minimum-positive-eigenvalue promise. This matches
the ordinary search time scale, not a polynomial-time breakthrough. A second
probe tests the full missing-harmonic kernel construction: its individual
reflections need no full QFT, but sparse subset selection and a common basis
for subset-size sums do not supply an efficient combined test. See
[`gi-pgm-note.md`, §§8–10](gi-pgm-note.md#8-a-constructive-decision-circuit-without-a-spectral-gap-promise),
[`experiments/gi_decision_amplification.py`](experiments/gi_decision_amplification.py),
[`experiments/gi_decision_probe.py`](experiments/gi_decision_probe.py), and
[`data/gi_decision_audit.json`](data/gi_decision_audit.json).

Combined-test follow-up: reversible relative coordinates and **one S_m QFT**
now give an explicit polynomial-cost symmetry reduction. The remaining
measurement acts on a known multiplicity-space matrix, with an explicit
near-isometric factor whose mean-squared Gram defect is **(m!−1)/2^t**.
Every anchor label retains the same normalization cost. The existing
absolute-value overlap method cannot improve it, but partial anchor erasure
along the subgroup chain has favorable exact moments. Efficient reflections
onto those intermediate image spaces are the concrete missing primitive.
See [`gi-pgm-note.md`, §11](gi-pgm-note.md#11-explicit-anchor-reduction-and-a-structured-erasure-target)
and [`data/gi_covariant_audit.json`](data/gi_covariant_audit.json).

Intermediate-reflection follow-up: subgroup coordinates reduce each encoded
image to a smaller-group image. For the subgroup generated by disjoint swaps,
**reversible binary linear algebra gives efficient image reflections**.
A direct commuting-batch test improves our constructed decision bound to
**√(m! / 2^⌊m/2⌋) poly(m, log(1/ε))**, including coherent testing and cleanup.
It remains factorial-time, not polynomial-time GI or a best general GI bound.
The elementary-binary HSP mechanism is known; the precise reflection and
batching derivations are given with no novelty certificate. General
noncommuting images remain open. See
[`gi-pgm-note.md`, §12](gi-pgm-note.md#12-constructive-intermediate-reflections-and-commuting-candidate-batches)
and [`data/gi_image_reflection_audit.json`](data/gi_image_reflection_audit.json).

Factorial-removal investigation: [`§13`](gi-pgm-note.md#13-removing-factorial-growth-a-sharper-decoder-target)
specializes known deterministic subgroup restriction and proves a conditional lifting theorem
for approximate batch decoders. Balanced Young subgroups have only a binomial
outer index, but the naive combination of child measurements has factorially
small overlap; larger solvable batches cannot fix the leading scale either.
At that checkpoint, no non-factorial coset-state runtime was established.
The target is now a coherent shared-flip product-group decoder, with explicit
completeness, soundness, sample, gate and workspace requirements. See
[`data/gi_nonfactorial_audit.json`](data/gi_nonfactorial_audit.json).

Joint-decoder follow-up: [`§14`](gi-pgm-note.md#14-joint-decoding-by-quotient-conversion-an-optimal-binary-step)
constructs a lossless **binary-factor quotient converter**. For arbitrary A,
it turns d+1 supplied states over (A × F₂ᵈ) wr Z₂ into one A wr Z₂ state,
preserves the null hypothesis, and has polynomial coherent cost. A matching
information bound proves d+1 copies optimal for exact conversion. Extending
this operation to the balanced nonabelian factor S_b with exp(O(m)) cost
would give the desired exp(O(m)) recurrence; **that extension remains open**.
Retaining ordinary child syndromes alone reproduces the original factorial
normalization. See [`data/gi_joint_decoder_audit.json`](data/gi_joint_decoder_audit.json).

**Nonabelian-converter construction:** [`§15`](gi-pgm-note.md#15-approximate-nonabelian-conversion-gives-a-subfactorial-decision-bound)
constructs an approximate quotient converter for a general symmetric factor
using subset cancellation and explicitly calibrated Grover amplification.
An unbalanced recursion gives **exp(½m log log m + O(m)) coherent gates**,
with exp(O(log³m)) supplied states and quasipolynomial retained qubits, at
constant error. This is for the rigid-GI-related order-two promise in
S_m wr Z₂, not arbitrary HSP or an improvement over explicit-input classical
graph-isomorphism algorithms. It improves our previous factorial-scale bound,
but **exp(O(m)) remains open**. The proof and small-instance reference circuits
have independent internal checks; a full large-instance gate compiler and
external theorem/novelty review remain outstanding. See
[`data/gi_subfactorial_audit.json`](data/gi_subfactorial_audit.json).

**2 December refinement:** [`§16`](gi-pgm-note.md#16-a-sharper-global-bound-and-converter-cost-barriers)
sharpens the gate bound to
**exp(½m(log log m − log log log m) + O(m))**, with the same
exp(O(log³m)) sample and retained-qubit bounds. A state-only stabilizer-chain
reduction extends the bound from decision to recovery of the hidden
permutation. The converter's local b! cost is **not** reduced: it is optimal
within the tested normalized-subset-stack amplification interface, and the
refined exponent is optimal up to O(m) in the specified split-cost recurrence.
Neither statement is a general quantum lower bound. A faster converter needs
a stronger operation: predict a nonempty parity of unknown signs from the
correlated nonabelian registers. That interface is now stated exactly;
**exp(O(m)) remains open**. The conservative asymptotic schedule is not a
finite-size speedup claim. See
[`data/gi_converter_progress_audit.json`](data/gi_converter_progress_audit.json)
for bounded reference checks and resource calculations, not compiled gate counts.

**Proof and priority review, 2 December 2026:** fresh-context internal audits
found no fatal or major defect in the converter or recursion. The note now
states the clean projector circuit, spectral domain, state-only access model,
base cases, coherent composition argument, and finite-gate/retained-workspace
accounting explicitly. These are AI-assisted checks, not external peer review.
The appropriate comparison is with the **√(m!) poly(m)** candidate-testing
benchmark derivable from established techniques, not only a factorial scan.
The improved runtime uses **quasipolynomial**, not polynomial, copies and
qubits. The novelty candidate is the resource-controlled approximate
nonabelian converter and its recursion; subgroup restriction, subset-projector
moments, generic amplification, and general decision/search reductions are
not claimed as new. See [the qualified comparison and review record](gi-pgm-note.md#17-proof-review-and-qualified-priority-statement).
The [AMR journal-version check](amr-journal-audit.md) verifies its improved
fixed-base statement, but the full journal proof remains inaccessible;
its complete growing-base specialization is unresolved. We therefore do
not assert an unqualified first or best-known result.

## Research history

Circuit decompositions of **A-matrices**: the k×k orthogonal matrices A(λ)
attached to a Young diagram λ with k addable cells by the symmetric-group
branching rule.  They are the local building blocks of the quantum Fourier
transform on Sₙ; the research question is whether their combinatorial
structure admits circuits below the generic O(k²) two-qubit-gate bound.

**What is known so far lives in [`RESULTS.md`](RESULTS.md)**, with the latest
structured-factorization work in [`NEW_METHODS.md`](NEW_METHODS.md).
[`report.md`](report.md) is the original March-2026 narrative;
[`ulv-note.md`](ulv-note.md) is a shareable expert note on the July-2026
HSS/ULV decomposition result, and [`ulv-proof.md`](ulv-proof.md) is the
proof draft for its Õ(k) rotation count.  Headlines:
all 4-addable A-matrices sit on the a = π/4 Weyl face and synthesize optimally
as 3 CNOT + 6 Ry; the family carries Cauchy/displacement-rank-1 structure
giving O(k log² k) *classical* algorithms; compilers do not beat O(k²) gates;
the CS sub-block recursion conjecture is falsified exactly; and A-matrices
are orthogonal HSS matrices with small observed ε-ranks, which a constructive
ULV factorization converts into ε-approximate circuits with near-linear
rotation counts.  New exact results include a Jacobi/Hahn factorization and
an asymptotic factor-of-two rotation saving for symmetric-content diagrams.

October update: a generator-QR prototype reduces general-content angle
arithmetic to O(k²), at the unchanged exact Givens count. An exact staircase
reduction to two Krawtchouk transforms, combined with 2026 binary SU(2)
circuits, gives a literature-based polylogarithmic approximate coherent
gate bound for that restricted family. Signed projective transport extends
it to some nonsymmetric diagrams. The reduction and clean flag handling are
tested; the fast quantum primitive is not compiled here. See
[`NEW_METHODS.md`](NEW_METHODS.md) for precision, scope, and encoding caveats.

Latest research pass: a **balanced overlap encoding** now gives a derived
near-linear approximate coherent resource bound for general integer
contents, including weight computation and cleanup. Its key bound is
‖|A|‖₂≤ceil(log₂ k)+1; logarithmic/inverse-distance multipole computations
supply the parameters without a dense matrix. Numerical components and a
fixed reversible-join logic verifier are tested, but the full arithmetic
and state-preparation circuit is not compiled. This
route uses near-linear workspace, not only a log-size data register.
There are also new rectangular-staircase Õ(√k) resource estimates and an
explicit two-QFT cotangent family with tested small Qiskit circuits.
These are enlarged-register quantum constructions, not shorter exact
Givens words. See [`NEW_METHODS.md`](NEW_METHODS.md), §§10–12.

Full-QFT theorem draft: **compact streaming induction** removes the repeated
linear-size shape handling. With the fixed-precision overlap construction,
the draft proves an **Õ(n^(5/2)) gate / Õ(n) workspace** bound for the
complete S_n QFT, including coherent angle computation. The formal theorem,
supporting lemmas and proof are in
[`subcubic-qft-theorem.tex`](subcubic-qft-theorem.tex), with a research summary in
[`NEW_METHODS.md`, §13](NEW_METHODS.md#13-a-subcubic-full-qft-compact-streaming-induction).
The full S_6 transform is checked against independent representation matrices;
directed-binary interval code certifies reference multipole weights and
balancing. The theorem uses a separate exact-rational truncation argument
with explicit polynomial word bounds. Its three internal audits added
54 targeted tests; that checkpoint passed 601 tests. This remains an
externally unreviewed circuit-existence theorem draft, not an already
compiled fault-tolerant implementation or practical benchmark.

Search beyond 5/2: the general exponent is unchanged. A new one-box transport
lemma gives an error-δ correction supported on **O(log(1/δ)) dimensions**;
turning its dense, shape-dependent subspace into a reusable coherent circuit
remains open. There is also a simpler direct-induction/amplification route
matching **Õ(n^(5/2))**, independent of fast A-matrix preprocessing, and a
clean **Õ(n)** permutation/transversal conversion. Exact fresh-input and
transversal-walk obstructions delimit the routes that cannot work as simple
local replacements. That checkpoint passed **766 tests**. See
[`NEW_METHODS.md`, §14](NEW_METHODS.md#14-pushing-below-52-shared-work-structure-and-explicit-obstructions).

Optimality audit: **5/2 is exponent-optimal for two explicitly restricted
modular architectures**, not proved optimal for arbitrary coherent QFT
circuits. The fresh local Ω(k) obstruction now holds even at small constant
error and every sufficiently large diagram size. The unrestricted lower
bound established here is Ω(n log n). Proofs and exact scope are in
[`qft-optimality-audit.tex`](qft-optimality-audit.tex) and `NEW_METHODS.md`, §15.
That checkpoint passed **976 tests**, including 210 new lower-bound checks.

Simpler theorem consolidation: [`simple-qft-theorem.tex`](simple-qft-theorem.tex)
now gives a standalone **Õ(n^(5/2)) gate / Õ(n) workspace** proof via direct
induction and full-unitary amplitude amplification. It does **not** depend
on fast A-matrix decomposition, multipoles, or compact shape encoding.
New bounded-product precision estimates, fixed-network reversible tableau
bookkeeping, and full-promise amplification checks account for coherent
angle computation, validation, and cleanup. See `NEW_METHODS.md`, §16,
and `RESULTS.md`, Finding 18. This is the preferred simpler theorem draft
for external review. That checkpoint passed **1193 tests**, including
**217 new checks** for this simpler construction.

Gate-level milestone: a **complete three-box induction step** now compiles
to an explicit, lazily emitted Clifford+T program, including shape-dependent
arithmetic and complete work-register reflections. All six valid input
columns, across both shapes, were checked with measured clean operator error
**0.00506**. The first, unoptimized compiler uses **17,138,782 elementary gates**
and **76,009 logical qubits**: an implementation check, not a practical speedup
or a compiled full QFT. See `NEW_METHODS.md`, §17, `RESULTS.md`, Finding 19,
and [`data/direct_induction_gate_M3_b9_c9.json`](data/direct_induction_gate_M3_b9_c9.json).
That checkpoint passed **1346 tests**, including **153 new gate-level checks**.
External proof review and publication-priority review remain separate tasks.

Audit and full-QFT milestone: the simpler theorem now gives explicit
**O(n^(5/2) L^5) gates / O(n L^3) live qubits**, where
L = 2 + ceil(log₂(n+1)) + ceil(log₂(1/ε)). Public classical compilation
costs n^(5/2) poly(L) **bit operations**, using a finite-precision synthesis
theorem. A guarded integer-arithmetic reference and independent amplification
tests accompany the audit. The entire **S₃ QFT** now compiles, including
right-tableau updates and shared dirty-workspace reuse without reset.
All six inputs give measured clean operator error **0.005074**, using
**29,545,004 Clifford+T gates and 76,019 logical qubits**. These large,
unoptimized counts are a correctness milestone, not a practical speedup.
The prototype is not yet the theorem's arbitrary-precision compiler.
See `NEW_METHODS.md`, §18, `RESULTS.md`, Finding 20, and
[`data/full_qft_gate_S3_b9_c9.json`](data/full_qft_gate_S3_b9_c9.json).
The full suite passes **1398 tests**, including **52 new precision,
composition, and whole-QFT checks**. The theorem source compiles successfully.

## Setup

```sh
uv sync          # installs the package (src/fourier) and all dependencies
uv run pytest    # structural, numerical, and circuit-regression tests
```

Dependencies of note: [`yungdiagram`](https://github.com/natestemen/yungDiagram)
(Young-diagram combinatorics), Qiskit, BQSKit, sympy.  `flagsynth` is a
private SSH git dependency (XanaduAI) used only by
`experiments/flagsynth_scaling.py`.

## Layout

```
src/fourier/          the library — one canonical implementation of everything
  diagrams.py         partition generators, k-addable enumeration, staircase
  amatrix.py          A(λ): numeric, exact-symbolic, generic-family symbolic,
                      real-content extension, Cauchy form + fast mat-vecs
  decompositions.py   Givens factorization, CS decomposition, CS butterfly,
                      dependency depth, Wei–Di optimal 2-qubit synthesis
  structured.py       arrowhead/Jacobi, skew-Cayley, and symmetric-content
                      parity factorizations
  staircase_lift.py   exact two-Krawtchouk lift, clean flag erasure, Dicke reference
  projective_transport.py  signed-permutation transport between content families
  compact_shapes.py  fixed-capacity reversible Frobenius shape/corner schedules
  weyl.py             Weyl coordinates, symbolic KAK (Tucci), leakiness,
                      block-rotation normal form
  circuits.py         one-hot Givens circuits, Wei–Di circuit, Qiskit/BQSKit
                      compile + gate-count helpers
tests/                pytest suite for all of the above
experiments/          thin scripts, one per research question (see below)
data/                 kept datasets (expensive to regenerate) and plots
```

The A-matrix convention (row/column ordering, constant column) is documented
once, in `src/fourier/amatrix.py`, and everything follows it.

## Experiments

Each script has a docstring stating the question it answers, the finding it
supports, and the expected result; all write plots to `data/plots/` and CSVs
to `data/`.  Run with `uv run python experiments/<name>.py --help`.

| Theme | Scripts |
|---|---|
| Weyl chamber (Finding 1) | `weyl_scan.py`, `symbolic_weyl_scan.py`, `family_weyl.py`, `param_family_weyl.py`, `ac_family_weyl.py`, `weyl_pointcloud.py`, `weyl_region.py`, `fsim_weyl.py`, `leakiness.py`, `block_rotation.py` |
| Compiler baselines (Finding 2) | `compile_benchmark.py`, `generate_u3_dataset.py`, `gun_u3_params.py` |
| Cauchy structure (Finding 3) | `cauchy_structure.py` |
| Recursion searches (Finding 4, 7) | `reduction_search.py`, `hook_guided_search.py`, `cs_subblock_match.py`, `cs_subblock_cauchy.py`, `relate_a_matrices.py`, `mixing_rank.py` |
| HSS structure (Findings 9–11) | `hss_structure.py`, `ulv_circuit.py`, `ulv_diversity.py`, `ulv_explicit_basis.py`, `ulv_scaling.py`, `ulv_accuracy.py`, `verify_proof_lemmas.py` |
| New structured routes | `ulv_core_transforms.py`, `quasiseparable_core.py`, `quasiseparable_cayley.py`, `five_givens_search.py` |
| Coherent-cost improvements | `structured_qr_probe.py`, `staircase_krawtchouk_lift.py` |
| New overlap/Fourier routes | `coherent_overlap_encoding.py`, `log_weight_multipole.py`, `reversible_join_probe.py`, `hilbert_block_encoding.py`, `rectangular_staircase_probe.py` |
| Subcubic full QFT | `streaming_induction.py`, `certified_multipole.py`, `precision_budget.py` |
| Simpler direct-induction theorem | `direct_induction_precision.py`, `direct_induction_bookkeeping.py`; quantum contracts in `tests/test_direct_induction_contract.py` |
| Complete gate-level induction | `direct_induction_gate_probe.py`, `direct_induction_gate_angles.py`, `direct_induction_gate_bookkeeping.py`, `reversible_gate_ir.py`, `finite_gate_lowering.py`, `gate_block_simulator.py` |
| Full small QFT and explicit precision audit | `full_qft_gate_probe.py`, `direct_qft_precision_schedule.py`; generic composition regressions in `tests/test_qft_composition_audit.py` |
| Beyond the 5/2 exponent | `prefix_amortization_probe.py`, `sublinear_core_probe.py`, `alternative_qft_probe.py`, `transversal_encoding_probe.py` |
| Restricted 5/2 optimality | `constant_error_local_probe.py`, `modular_lower_bound_probe.py`, `amplification_lower_bound_probe.py` |
| Synthesis (Findings 5, 6, 8) | `wei_di_synthesis.py`, `givens_vs_cs.py`, `brickwork.py`, `flagsynth_scaling.py`, `raau3_layers.py`, `min_givens_count.py` |
| Symbolic / small cases | `symbolic_small_amatrices.py`, `symbolic_mn_family.py`, `random_3qubit.py` |

## Data

| Path | What | Regenerate |
|---|---|---|
| `data/4_addable_size_23_u3_cnot.csv` | per-gate u3 params + Weyl coords, BQSKit-compiled, every 4-addable diagram to size 23 | expensive — `experiments/generate_u3_dataset.py` |
| `data/u3_params.csv` | u3 params, BQSKit opt-4, 4-addable to size 20 | expensive — same script |
| `data/weyl_4_addable_size_25.csv` | Weyl (a,b,c) per diagram to size 25 | minutes — `experiments/weyl_scan.py` |
| `data/quasiseparable_core.csv` | sequential core-Givens count/error sweep | seconds — `experiments/quasiseparable_core.py` |
| `data/quasiseparable_cayley.csv` | all-cut ranks of A and its Cayley generator | seconds — `experiments/quasiseparable_cayley.py` |
| `data/direct_induction_gate_M3_b9_c9.json` | complete M=3 native/Clifford+T induction audit, all six columns | `experiments/direct_induction_gate_probe.py --level 3 --fraction-bits 9 --angle-bits 9` |
| `data/full_qft_gate_S3_b9_c9.json` | entire S₃ native/Clifford+T QFT, all six group inputs, shared workspace and boundaries | `experiments/full_qft_gate_probe.py --degree 3 --fraction-bits 9 --angle-bits 9` |
| `data/plots/` | figures; regenerable by the experiment named in each file |

## History

This repo began as ~70 one-off scripts plus a notebook; it was reorganized
(library + experiments + tests) in July 2026.  The pre-reorganization state
is preserved in git history — every deleted script is recoverable from the
commit tagged `pre-reorg` (or the commit history before the reorganization
commit).
