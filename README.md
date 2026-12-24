# fourier

This project studies the quantum Fourier transform (QFT) on the symmetric
group $S_n$. The full transform takes a permutation to a superposition
of Young diagrams with **both** tableau indices. The main question is how
many elementary gates it takes to do this coherently and erase the workspace.

## Where the argument stands

| Scope | Gate count | Where to start |
| --- | --- | --- |
| Standalone paper, all inputs | $O(n^{5/2}\Lambda^5)$ | [Direct induction proof](paper.tex) · [PDF](output/pdf/paper.pdf) |
| Batched schedule without slabs, research draft | $O(n^{3/2}\Lambda^7)$ | [Manuscript](docs/qft/hexagon/main.tex) · [Staircase cut and recursion](docs/qft/routing/slab-free.md) · [Finite comparison](docs/qft/compiler/seed-walk-cost.md) |
| Earlier batched theorem draft, all inputs | $O(n^{3/2}T^{54}\Lambda^7)$ | [Finite-gate bound](docs/qft/routing/finite-resources.md) · [Recurrence](docs/qft/routing/three-halves.md) |
| Polylogarithmic displacement or residual size | Proposed quasilinear bounds | [Bounded displacement](docs/qft/growth/bandwidth.md) · [Small residual diagrams](docs/qft/growth/core.md) |

Here $T=2+\lceil\log_2(n+1)\rceil$ and
$\Lambda=T+\lceil\log_2(1/\epsilon)\rceil$. The revised schedule
uses $O(n\Lambda^6)$ live qubits at diamond-norm error at most
$\epsilon$ in the analytic argument. Its packed routing and revised
cost recurrence have not been verified in Lean. The [QFT guide](docs/qft/README.md) maps the proof,
the compiler, the checks and the open problems. The [two-page note](docs/qft/research-note/young-qft-note.tex)
sketches the construction. The [build instructions](docs/qft/hexagon/submission.md)
cover the full manuscript and its source archive.

The [signed strip circuit](docs/qft/induction/strip-fast.md)
prepares any length-$H$ strip in $\widetilde O(H)$ gates in the
analytic model. For interior crossings, [routing by a conserved count](docs/qft/routing/defect-routing.md)
gives $K^{2+o(1)}$ gates at inverse-polynomial error on some grids with
$K$ long runs per side. [Bounded-side rounding](docs/qft/routing/boxed.md)
speeds up short permutations and grids with unequal active lengths.
[Row and column covers](docs/qft/routing/cover.md) give a separate
two-index bound on restricted Fourier inputs. For grids with every
margin $K/2$, [changing the split of paired runs](docs/qft/routing/pair-polar.md)
gives a proposed quasilinear circuit on sectors with total pair
defect $O(K)$. A fully active balanced grid still has a cubic budget
in $K$ in the worst case at $n=K^2$. These improvements
are outside the Lean verification and the finite resource tables.

The [recursive multiplicity construction](docs/qft/routing/uniform-words.md)
reduces the unrestricted QFT to exposing one tableau of a signed
word with equal letter frequencies. Each merge can use any coherent
basis for repeated copies. [Sharing letter capacity](docs/qft/routing/word-refill.md)
brings the required word length to $2m+O(\sqrt m)$ at a merge
of size $m$. A [physical encoding](docs/qft/routing/tree-intertwiner.md)
stores all retained copy data in $O(n\log(2n))$ qubits over the tree.
The [direct readout and cleanup](docs/qft/routing/content-pulses.md)
use polylogarithmic integrated exchange time in a model allowing
many simultaneous swaps at unit strength per pair. Their
elementary-gate cost is still open.

On the spin approach, a [two-row mixed transform](docs/qft/spin/two-row-converter.md)
and a [full Clifford swap at height two](docs/qft/spin/two-row-full-swap.md)
have quasilinear gate constructions. The [unrestricted reductions](docs/qft/alternatives.md#spin-factorization-and-terminal-exchanges)
still require fast operations at growing height.

The [Lean verification](lean/README.md) proves that a sweep of individual
box crossings computes the full two-index Young QFT for every size.
The [grouped grid](lean/Fourier/GridFourier.lean) also computes it with
shape-dependent signed rectangles and restores the saved registers.
This ideal identity holds for every size within a legal public layout.
The [synchronized program](lean/Fourier/GridParallel.lean) works on
superpositions of sizes. Lean also verifies the [free exterior degree](lean/Fourier/ForcedGrid.lean)
and [reversible mass computation](lean/Fourier/FmmMassRates.lean).
The [signed window proof](lean/Fourier/PaddedWindow.lean) now includes
physical antisymmetrization and its inverse for every degree. It assumes
a common circuit for the intervening particle operations.
The [gate, space and diamond-error bounds](lean/Fourier/GridCompiled.lean)
remain conditional on constructing the local circuit segments and
proving their total cost.

The proposed three-halves construction batches insertions into a grid.
It makes short permutations cheaper by canceling a shared prefix of an
auxiliary transform. The [revised recursive cost](docs/qft/routing/slab-free.md#6-an-explicit-contraction-and-error-budget)
counts simultaneous changes of tableau index by decreasing band size.
The [balanced exterior walk](docs/qft/compiler/balanced-boxes.md) reduces
rotation counts at the cost of extra table arithmetic. The
[adjacent-box walk](docs/qft/compiler/adjacent-boxes.md) removes that
iteration. At finite sizes the [comparison-coin walk](docs/qft/compiler/uniform-particle.md)
eliminates computed particle rotations, and
[projected inverse induction](docs/qft/compiler/packed-children.md)
reduces amplification when a child has a prescribed tableau.

The [logical resource guide](docs/qft/compiler/qft-resources.md) compares
small compiled circuits with two direct-induction schedules.
The [per-degree table](data/qft_resources.csv) reports qubits, Toffolis
and CNOTs through $n=10{,}000$ at channel error $10^{-6}$, including
the cost of recomputing intermediate results to reduce workspace.

At channel error $10^{-6}$ the [one-grid Clifford+T estimate](docs/qft/compiler/seed-walk-cost.md)
first falls below the direct generator rotations alone at a sampled
$n=22{,}500$ when both compilers can look up axial angles. With the
earlier CORDIC generators, the corresponding samples are $6{,}000$
with standard Toffolis and $7{,}500$ with phase cancellation. These
are estimates for specific finite circuits with direct children.
Even at $10{,}000$ the grid reserves over 50 million table qubits.
Independent proof review and compilation of the full recursive circuit
remain open.
**A fixed power saving below
$3/2$ on all inputs remains open.** The [rounded rectangle reduction](docs/qft/routing/rounded-target.md)
specifies a sufficient next step.

## Paper and implementation

In [*A subcubic quantum Fourier transform for the symmetric group*](output/pdf/paper.pdf),
Nate Stemen (IonQ) gives the direct-induction argument with $O(n\Lambda^3)$
live qubits. The [technical predecessor](simple-qft-theorem.tex) and the
[earlier streaming proof](subcubic-qft-theorem.tex) are available separately.

The [complete $S_3$ prototype](data/full_qft_gate_S3_b9_c9.json) uses
29,545,004 Clifford+T gates and 76,019 logical qubits. Its measured clean
operator error is 0.005074. It uses bounded precision. The newer
[exterior compiler](docs/qft/compiler/exterior-compiler.md) implements
one local operation of the grid construction.

The [source audit](data/paper_source_audit.json) and [internal reviews](data/paper_review_audit.json)
record AI-assisted checks and access limitations. Independent peer review,
priority assessment and author confirmation of funding and competing
interests remain outstanding.

## Run the checks

Use Python 3.13 and [uv](https://docs.astral.sh/uv/). The lockfile
pins the public [Young diagram library](https://github.com/natestemen/yungDiagram)
to the revision used for the branching checks.

```sh
uv sync --locked
uv run --locked python -m pytest -q
latexmk -pdf -outdir=output/pdf paper.tex
```

The last command rebuilds the direct-induction paper and requires TeX.
The [batched paper](docs/qft/hexagon/submission.md) has a separate build.
The [QFT guide](docs/qft/README.md#checks) lists focused test commands.
The [Lean build and axiom audit](lean/README.md#build-and-inspect) run
separately with Lake.

The default environment covers the full Python test suite. Only the
optional `fourier.circuits.bqskit_counts` adapter needs `bqskit[ext]`.
For a script that calls it, use `uv run --with 'bqskit[ext]' python script.py`.

## Research notes

- [Results and evidence](RESULTS.md) connects each QFT construction to its
  proof, numerical checks or compiled circuit. The [induction notes](NEW_METHODS.md)
  give the derivations and precision audits.
- [Branching matrices](docs/a-matrices.md) covers the local reference
  calculations, exact parity split, approximate ULV factorization and
  coherent overlap encoding used in the streaming proof.
- [Alternative QFT reductions](docs/qft/alternatives.md) covers crossed
  recoupling, spin, matching and lower bounds.
- [Graph-isomorphism measurements](docs/graph-isomorphism.md) tracks the
  separate hidden-swap and joint-detector experiments.
