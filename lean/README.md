# Lean verification of the Young QFT

**The exact mathematical transform is verified for every size.**
[`Fourier.Young.fourier`](Fourier/Canonical.lean) constructs the full
two-index Fourier equivalence over $S_n$, with inversion and Parseval.
Lean supplies the orthogonal representations and proves the dimension
identity, including at $n=0$.

**The batched circuit theorem remains conditional.**
[`Fourier.Young.canonical_batched_qft`](Fourier/Canonical.lean) applies
the [finite-resource proof](../docs/qft/routing/finite-resources.md) to
this specific transform. It requires a proof that the circuit computes
the ideal columns and meets local resource and accuracy estimates.

## Build and inspect

Use [Elan](https://github.com/leanprover/elan) from the repository root.
The project pins Lean and Mathlib to v4.29.0. The first build needs access
to the repositories and Mathlib cache.

```sh
cd lean
lake exe cache get
lake build
```

The default build includes [Audit.lean](Audit.lean). It traverses axiom
dependencies of the declarations in the imported Fourier modules, including
private helpers. It rejects anything beyond `propext`, `Classical.choice` and
`Quot.sound`. It also checks the precision example from §6, the first
non-base width and two bisections. Use `lake env lean Audit.lean` to repeat
the audit. The audit detects unfinished proofs. It does not validate that
the mathematical definitions model the intended circuit.

## What the main theorem says

Set $p=\lceil\log_2(1/\epsilon)\rceil$, $T=2+\lceil\log_2(n+1)\rceil$
and $\Lambda=T+p$ for $0<\epsilon\le1/2$. Fix a finite reference register.
The [target](Fourier/Batched.lean) acts on the size, permutation and
reference basis by
$$
 |d,g,r\rangle\longmapsto
 \sum_{\lambda\vdash d}\sum_{P,Q}
 \sqrt{\frac{f^\lambda}{d!}}\,
 \rho_\lambda(g)_{P,Q}\,|d,\lambda,P,Q,r\rangle .
$$
Here $f^\lambda$ counts standard tableaux. The input and output embeddings
specify the clean states in a common ambient space. [Unitary](Fourier/Unitary.lean)
proves that this direct sum is a linear isometric equivalence for any finite
reference. It identifies its columns with the specification used by the
circuit proof. Two implementation obligations remain.

| Required input | What a concrete proof must supply |
| --- | --- |
| [`Billed`](Fourier/Rates.lean) | A nested schedule with a [legal list of children](Fourier/Frames.lean) per frame, correct gate prices, suspended allocations, width and ambient bounds, a polynomial slot cap and [local error allowances](Fourier/Precision.lean). Every physical [step](Fourier/Hybrid.lean) must be a global reversible isometry fixing zero and meet its tolerance on the entire promised subspace. |
| [`Hybrid.BasisProof`](Fourier/Superposition.lean) | Linear ideal maps on subspaces, every ideal prefix promise on the input basis, and the exact target column on each basis input, including cleanup. The physical estimates must hold on superpositions already at the local level. |

The [conclusion](Fourier/Execution.lean) bounds the clean forward error
on every clean input $x$ by $\epsilon\|x\|/2$. On every clean output $y$
the physical inverse has error at most $\epsilon\|y\|/2$. Lean also
bounds frame count, total gate price and peak allocated space. Only ideal
prefix states must satisfy each promise. The physical circuit can carry
leakage into the next operation.

## From local costs to total costs

For width $b$, ambient cap $N\le 2n$, and $r\le b^{10}$ padded local
error slots, put $D=T+p+22+\lceil(6/5)\log_2 n\rceil+
\lceil\log_2\max(1,r)\rceil$. The [local hypotheses](Fourier/Rates.lean)
bound gates and suspended qubits by
$$
 A b^{6/5}N^{3/10}t^4J^2D^7,\qquad
 B b^{2/5}N^{3/5}t^4J^2D^6 .
$$
Take $N=b$ for a full grid. The constants $A,B$ must be uniform over
size and precision to obtain asymptotic bounds. With
$I_k=2^{1640}32^k$, Lean derives
$$
 \#\mathrm{frames}\le2^{21}n^{6/5},\qquad
 G\le32(2^{17}A I_7)n^{3/2}T^{54}\Lambda^7,\qquad
 S\le30(2B I_6)nT^{54}\Lambda^6 .
$$
These are loose bounds. The direct cutoff is $2^{4096}$.

* [Layout](Fourier/Layout.lean) proves the floor, ceiling and packing
  inequalities for every width above the cutoff. [Contraction](Fourier/Contraction.lean)
  and [Frames](Fourier/Frames.lean) bound the sum of child weights by
  $31/32$ of the parent. [Resources](Fourier/Resources.lean) charges a
  single counting potential with the root ambient bound. This suffices
  for the gate exponent without a separate work potential.
* The call order in [Rates](Fourier/Rates.lean) requires a child to
  return before its sibling runs. The parent remains live throughout.
  The peak uses a maximum across siblings. Same-width calls spend one
  unit of a decreasing rank. Adjoint and masked occurrences pay separately.
* [Overhead](Fourier/Overhead.lean) and [Accuracy](Fourier/Accuracy.lean)
  bound the logarithmic factors and prove that $p$ is the least sufficient
  nonnegative precision index. Exact operations contribute to price even
  if they use no error allowance.
* [Observable](Fourier/Observable.lean) bounds the change in a bounded
  observable by $\epsilon\|O\|$, including after ignoring finite workspace,
  for supported sums of dyads of total norm product at most one. This
  requires the hypotheses on the enlarged space for each reference.

## How the exact transform is proved

1. **Construct the generators.** [Contents](Fourier/Contents.lean) models
   standard tableaux as linear extensions of Mathlib Young diagrams.
   [Axial](Fourier/Axial.lean) proves that entries at most two positions
   apart have different contents. [WordAction](Fourier/WordAction.lean)
   checks the square, far commutation and three-letter braid relations
   on content words under the corresponding local gap bounds.
   [OrthogonalForm](Fourier/OrthogonalForm.lean) restricts to tableaux.
   Illegal adjacent exchanges have zero amplitude, and a legal exchange
   uses the nonnegative square root.
2. **Extend to permutations.** [PermLift](Fourier/PermLift.lean) proves
   that every adjacent-descent sorting choice gives the same product,
   using the two- and three-step relations. [Representation](Fourier/Representation.lean)
   constructs the homomorphisms and proves inverse by transpose.
   [Murphy](Fourier/Murphy.lean), [Connectivity](Fourier/Connectivity.lean)
   and [Young](Fourier/Young.lean) supply the spectral criterion for
   [Schur orthogonality](Fourier/Schur.lean).
3. **Count the labels.** [ShapeCount](Fourier/ShapeCount.lean) gives a
   finite type of shapes. [BranchCount](Fourier/BranchCount.lean) removes
   the last entry bijectively. [Corners](Fourier/Corners.lean) proves
   $DU=UD+I$ on positive levels of the Young lattice, with $U$ the
   [one-box incidence operator](Fourier/Incidence.lean) and $D$ its
   transpose. [Dimension](Fourier/Dimension.lean) handles the empty
   level and deduces both
   $\sum_{\nu\succ\mu}f^\nu=(n+1)f^\mu$ and
   $\sum_{\mu\vdash n}(f^\mu)^2=n!$.
4. **Invert.** [Transform](Fourier/Transform.lean) proves orthonormal
   rows from the coefficient identities. The dimension theorem turns
   this into a square unitary with an explicit adjoint.
   [Covariance](Fourier/Covariance.lean) checks that routing
   $g\mapsto a g b^{-1}$ acts on the two tableau indices by
   $\rho(a)$ and $\rho(b)$, respectively.

## Induction and bands

[Restriction](Fourier/Restriction.lean) proves the branching rule for
the stabilizer of the last letter. [Prefix](Fourier/Prefix.lean) iterates
it to arbitrary prefix cuts and proves that each suffix path labels an
independent copy. [Transversal](Fourier/Transversal.lean) uses the
same cycles as the [paper](../paper.tex). The [branch weights](Fourier/BranchWeights.lean)
are normalized and turn the smaller Fourier coefficient into the larger one.

[Induction](Fourier/Induction.lean) derives the one-box recurrence for
arbitrary complex amplitudes. [OneBox](Fourier/OneBox.lean) proves both
matrix identities for each fixed predecessor, including orthogonality
between distinct tags. [TagErasure](Fourier/TagErasure.lean) retains
the tag, proves the full block overlap $1/\sqrt{n+1}$, and attenuates it
to the exact amplification angle. [Amplification](Fourier/Amplification.lean)
then gives exact ideal erasure in $r=\lceil\sqrt{n+1}\rceil$ rounds
and error at most $(4r+1)\eta$ per unit input for launch error $\eta$.

For the batched construction, [BandFilling](Fourier/BandFilling.lean)
identifies **all** fillings of a consecutive translated straight shape
with the exterior fixed. [BandAction](Fourier/BandAction.lean) proves
that permutations supported on that interval act by the smaller Young
matrices. [BandExtraction](Fourier/BandExtraction.lean) computes the
actual subgroup Fourier amplitudes, including zero amplitudes off that
copy. [Carrier](Fourier/Carrier.lean) handles coherent reseeding and
restoration through linear maps on multiplicities.

## What is still open in Lean

The one-box identity is a reference for the ideal action. The faster
schedule also needs proofs for the signed open cells, matching updates,
virtual cuts and their composition across a whole grid. The band lemmas
start with a consecutive translated straight region. The proposed routing
must supply such regions whenever it invokes the lemmas.

A verified gate emitter must account for register encodings, arithmetic,
synthesis, the launches and reflections, local costs, live wires and
classical uniformity. The trace-norm characterization of dyadic
decompositions and the diamond-norm statement also remain open.
