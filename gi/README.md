# Graph-isomorphism measurement investigation

Start with [§19 of the main note](pgm-note.md#19-erasing-a-known-translation-label-a-single-exponential-recursion)
for the decoder result. The [experiments](experiments/), [tests](tests/),
and [audit reports](data/) are collected here. See [Running the experiments](#running-the-experiments)
for commands.

## Results and checkpoints

**12 December 2026: the one-bit detector.** A [phase-readout reduction](one-bit-detector.md)
turns any proposed joint detector into a sampler for the hidden swap,
without a block-destination search. This is a way to test designs; it
does not improve the proved runtime or supply a polynomial-time detector.
The [matched-edge experiment](point-detector.md) gives a more local
target and a tight copy threshold for reading point images before decoding.
An explicit [coherent many-copy detector](coherent-mask-detector.md)
has a nonzero signal from interfering different subset tests, but even
exponentially many parallel subsets do not give inverse-polynomial advantage
in this one-layer construction.

**Predict one matched pair before decoding the whole permutation.** We
now have three benchmarks for the same task (\(m\) vertices per half):

| Joint pair predictor | Supplied copies | Work for one output | Success above \(1/m\) |
|---|---:|---|---|
| [Pretty-good measurement on all copies](edge-benchmark.md) | \(\lceil\log_2((m-1)!+1)\rceil\) | No polynomial circuit known here for these effects | At least \(1/(3m)\) for \(m\ge3\) |
| [Reuse the copies after each unsuccessful subset test](edge-coupling.md) | \(\lceil\log_2(R+1)\rceil\) | \(R\,\mathrm{poly}(m,\log R)\) gates | For polynomial \(R\), nearly \(R\) times the one-filter bias; still factorially small |
| [Keep only two one-dimensional sectors](edge-coupling.md#a-narrow-filter-reaches-inverse-polynomial-advantage-at-factorial-squared-cost) | \(O(m\log m)\) | \(((m-1)!)^2\,\mathrm{poly}(m)\) gates | At least \(1/(64m)\) ideally for \(m\ge5\); same order after gate synthesis |

There is a [scalable small-copy separation](edge-hierarchy.md): the
polynomial-gate circuit with about \(5\log_2 m\) copies beats **every**
measurement on \(\lfloor\log_2 m\rfloor\) copies by an asymptotic factor
of at least \((1-o(1))m^2\) in excess accuracy. Both excess probabilities
are still factorially small.
The [collective filter](edge-collective.md) gives an alternative circuit
baseline with square-root-factorial cost. The [point score itself](edge-learning.md)
can be encoded efficiently even though reading it as a single normalized
number fails. The [physical encoder](edge-score-encoder.md) shows
explicitly why a useful pair *conditional* on success can still be a poor
predictor. None of these results improves the single-exponential runtime
below. An efficient inverse-polynomial pair predictor would already suffice
for [full recovery by repeated sampling](point-detector.md#a-weak-predictor-would-recover-the-whole-permutation-too).

**11 December 2026: single-exponential decoder.** On the specified
order-two promise in S_m wr Z₂, [§19 of the research note](pgm-note.md#19-erasing-a-known-translation-label-a-single-exponential-recursion)
derives **(3√3/2)^(m+o(m)) elementary gates**, with quasipolynomially
many supplied mixed coset states and retained qubits, for constant-error
decision and permutation recovery. The local converter replaces its b!
amplification cost by a call to a smaller decoder to erase an internally
generated translation label. A cutoff tied to the original degree controls
the total sample count. This is an internally checked analytic upper
bound, not a polynomial-time algorithm, an improvement for explicit
input graphs, a compiled large-scale circuit, or a priority certificate.
The earlier checkpoints below document the route to this result.

[`pgm-note.md`](pgm-note.md) studies the pretty-good measurement for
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
[`experiments/pgm_probe.py`](experiments/pgm_probe.py), with results in
[`data/pgm_audit.json`](data/pgm_audit.json). The probe exhausts the
Fourier blocks of its small instances; it is not an efficient quantum
implementation. This investigation does not change the QFT paper's claim.

Decision-only follow-up: an explicit randomized two-projector circuit now
achieves error ε using **O(√(m!) log(1/ε)) candidate-stack calls**, polynomially
many coset states, and no minimum-positive-eigenvalue promise. This matches
the ordinary search time scale, not a polynomial-time breakthrough. A second
probe tests the full missing-harmonic kernel construction: its individual
reflections need no full QFT, but sparse subset selection and a common basis
for subset-size sums do not supply an efficient combined test. See
[`pgm-note.md`, §§8–10](pgm-note.md#8-a-constructive-decision-circuit-without-a-spectral-gap-promise),
[`experiments/decision_amplification.py`](experiments/decision_amplification.py),
[`experiments/decision_probe.py`](experiments/decision_probe.py), and
[`data/decision_audit.json`](data/decision_audit.json).

Combined-test follow-up: reversible relative coordinates and **one S_m QFT**
now give an explicit polynomial-cost symmetry reduction. The remaining
measurement acts on a known multiplicity-space matrix, with an explicit
near-isometric factor whose mean-squared Gram defect is **(m!−1)/2^t**.
Every anchor label retains the same normalization cost. The existing
absolute-value overlap method cannot improve it, but partial anchor erasure
along the subgroup chain has favorable exact moments. Efficient reflections
onto those intermediate image spaces are the concrete missing primitive.
See [`pgm-note.md`, §11](pgm-note.md#11-explicit-anchor-reduction-and-a-structured-erasure-target)
and [`data/covariant_audit.json`](data/covariant_audit.json).

Intermediate-reflection follow-up: subgroup coordinates reduce each encoded
image to a smaller-group image. For the subgroup generated by disjoint swaps,
**reversible binary linear algebra gives efficient image reflections**.
A direct commuting-batch test improves our constructed decision bound to
**√(m! / 2^⌊m/2⌋) poly(m, log(1/ε))**, including coherent testing and cleanup.
It remains factorial-time, not polynomial-time GI or a best general GI bound.
The elementary-binary HSP mechanism is known; the precise reflection and
batching derivations are given with no novelty certificate. General
noncommuting images remain open. See
[`pgm-note.md`, §12](pgm-note.md#12-constructive-intermediate-reflections-and-commuting-candidate-batches)
and [`data/image_reflection_audit.json`](data/image_reflection_audit.json).

Factorial-removal investigation: [`§13`](pgm-note.md#13-removing-factorial-growth-a-sharper-decoder-target)
specializes known deterministic subgroup restriction and proves a conditional lifting theorem
for approximate batch decoders. Balanced Young subgroups have only a binomial
outer index, but the naive combination of child measurements has factorially
small overlap; larger solvable batches cannot fix the leading scale either.
At that checkpoint, no non-factorial coset-state runtime was established.
The target is now a coherent shared-flip product-group decoder, with explicit
completeness, soundness, sample, gate and workspace requirements. See
[`data/nonfactorial_audit.json`](data/nonfactorial_audit.json).

Joint-decoder follow-up: [`§14`](pgm-note.md#14-joint-decoding-by-quotient-conversion-an-optimal-binary-step)
constructs a lossless **binary-factor quotient converter**. For arbitrary A,
it turns d+1 supplied states over (A × F₂ᵈ) wr Z₂ into one A wr Z₂ state,
preserves the null hypothesis, and has polynomial coherent cost. A matching
information bound proves d+1 copies optimal for exact conversion. Extending
this operation to the balanced nonabelian factor S_b with exp(O(m)) cost
would give the desired exp(O(m)) recurrence; **that extension remains open**.
Retaining ordinary child syndromes alone reproduces the original factorial
normalization. See [`data/joint_decoder_audit.json`](data/joint_decoder_audit.json).

**Nonabelian-converter construction:** [`§15`](pgm-note.md#15-approximate-nonabelian-conversion-gives-a-subfactorial-decision-bound)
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
[`data/subfactorial_audit.json`](data/subfactorial_audit.json).

**2 December refinement:** [`§16`](pgm-note.md#16-a-sharper-global-bound-and-converter-cost-barriers)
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
[`data/converter_progress_audit.json`](data/converter_progress_audit.json)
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
not claimed as new. See [the qualified comparison and review record](pgm-note.md#17-proof-review-and-qualified-priority-statement).
The [AMR journal-version check](amr-journal-audit.md) verifies its improved
fixed-base statement, but the full journal proof remains inaccessible;
its complete growing-base specialization is unresolved. We therefore do
not assert an unqualified first or best-known result.

## Related notes

- [Joint measurements](joint-spectrum.md), [coupling the two data banks](bank-detector.md), and [commuting kernels](commuting-kernels.md)
- [Discarding the anchor](gauge-pinching.md), [spectator registers](edge-spectators.md), and [conditional point scores](edge-transcript.md)

## Running the experiments

Run the experiments as Python modules from the repository root. Some use
the shared [QFT probe](../experiments/alternative_qft_probe.py).

```sh
.venv/bin/python -m gi.experiments.pgm_probe --m 3 --copies 1 2 3 4
.venv/bin/python -m pytest -q gi/tests
```

The default repository test run also includes these tests. Saved audit
reports preserve the paths and hashes recorded at the time of each run.
For a fresh audit, use the current module path, for example
`.venv/bin/python -m gi.experiments.binary_fiber_reflection --audit`.
