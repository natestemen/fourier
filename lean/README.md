# Lean verification of the batched Young QFT

**Partial verification.** [`Fourier.Young.batched_qft`](Fourier/Batched.lean)
connects the [finite-resource argument](../docs/qft/routing/finite-resources.md)
to the two-index Fourier matrix on $S_d$ for $0\le d\le n$. It proves a
conditional theorem for every circuit meeting three explicit obligations.
Constructing such a family for all $n$ remains open in Lean.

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
specify the clean states in a common ambient space. Lean proves the following
implication for all complex amplitudes $x$, including entangled inputs.

| Required input | What a concrete proof must supply |
| --- | --- |
| [`Young.Data`](Fourier/Batched.lean) | A real orthogonal representation family at every size, its [adjacent diagonal and support laws](Fourier/Murphy.lean), and $\sum_\lambda(f^\lambda)^2=d!$. The generator conditions leave the choice of tableau phases to the family. |
| [`Billed`](Fourier/Rates.lean) | A nested schedule with a [legal list of children](Fourier/Frames.lean) per frame, correct gate prices, suspended allocations, width and ambient bounds, a polynomial slot cap and [local error allowances](Fourier/Precision.lean). Every physical [step](Fourier/Hybrid.lean) must be a global reversible isometry fixing zero and meet its tolerance on the entire promised subspace. |
| [`Hybrid.BasisProof`](Fourier/Superposition.lean) | Linear ideal maps on subspaces, every ideal prefix promise on the input basis, and the exact target column on each basis input, including cleanup. The physical estimates must hold on superpositions already at the local level. |

The [conclusion](Fourier/Execution.lean) bounds the clean forward error
and the error of the physical inverse on the ideal output by
$\epsilon\|x\|/2$ each. It also bounds frame count, total gate price and peak
allocated space. No assumption about the actual state satisfying the next
promise after leakage is needed.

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

## Independent components and remaining work

[Contents](Fourier/Contents.lean), [ShapeCount](Fourier/ShapeCount.lean)
and [Connectivity](Fourier/Connectivity.lean) use Mathlib Young diagrams.
They prove finiteness, separation by content sequences, connectivity by
standard adjacent exchanges and an axial distance bound. [Murphy](Fourier/Murphy.lean)
and [Young](Fourier/Young.lean) derive Jucys–Murphy diagonalization and
nonzero exchange amplitudes. [Schur](Fourier/Schur.lean) derives
coefficient orthogonality by averaging. [Transform](Fourier/Transform.lean)
proves inversion and Parseval using the dimension count and connects
uniform controlled action to [carrier extraction](Fourier/Carrier.lean).
The carrier proofs cover reseeding and restoration across linear transport
of the multiplicity space.

[Amplification](Fourier/Amplification.lean) proves exact phase and the
$(4r+1)\eta$ perturbation bound from a scaled isometric block identity.
The two-launch bound with physical cleanup is $(8r+2)\eta$ when the
ideal walk reaches the specified image. These component lemmas are
available to prove local circuit obligations. The resource theorem does
not assert that a particular circuit uses them.

An end-to-end verification still needs the representation and dimension
constructions, the signed grid and panel identities with the chosen phases,
and a verified gate emitter. In particular Lean has yet to connect the
emitter to the slot counts, local arithmetic and synthesis errors, live
wires, or classical uniformity claim. The trace-norm characterization of
dyadic decompositions and the diamond-norm statement also remain open.
