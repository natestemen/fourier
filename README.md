# Quantum Fourier transform over the symmetric group

The [paper](output/pdf/young-qft-hexagon.pdf) gives a uniform circuit for the
full quantum Fourier transform over $S_n$. At fixed error the circuit uses
$\widetilde O(n^{3/2})$ gates. It takes a permutation in one-line notation
to a superposition of Young diagrams with **both** tableau indices.

[Hexagon 2612.10654v1](https://hexagonmath.org/2612.10654v1) · [LaTeX source](docs/qft/hexagon/main.tex) · [Two-page overview](docs/qft/research-note/young-qft-note.tex) · [Build instructions](docs/qft/hexagon/submission.md)

## Gate and qubit bounds

For $n\ge 1$ and $0<\epsilon\le 1/2$, let
$D=2+\lceil\log_2(n+1)\rceil+\lceil\log_2(1/\epsilon)\rceil$.
Theorem 1.1 gives the following bounds on all inputs.

| Clifford+T gates | Peak live qubits |
| --- | --- |
| $O(n^{3/2}D^5)$ | $O(nD^5)$ |

The revised [exterior circuit](docs/qft/hexagon/circuits.tex) sharpens
the logarithmic factors in [version 1](https://hexagonmath.org/2612.10654v1).

A separate [research note](docs/qft/compiler/three-logs.md) proposes
$O(n^{3/2}D^3)$ gates and $O(nD+D^2)$ live qubits for the same transform.
It uses a compressed multipole tree and cumulative mass lookups.
These estimates are outside the manuscript and its Lean checks.
The [literature review](docs/qft/recent-transforms.md) also covers
[finite circuit savings](data/qft_phase/README.md) and the
[wreath product extension](docs/qft/routing/wreath.md).

The count includes coherent data access and workspace cleanup.
The circuit achieves diamond-norm error at most
$\epsilon$ in the analytic argument. Lean checks the [revised recurrence
and error budget](lean/Fourier/StaircaseCharges.lean) and reduces the
[current theorem](lean/README.md#current-manuscript) to constructing
and pricing the local circuits with one uniform generator. The
[per-file Fourier lists](lean/Fourier/StaircaseFourierScanFiles.lean)
and [active exchange](lean/Fourier/StaircaseActiveExpansion.lean)
now have conditional circuit bounds. The [remaining work](lean/README.md#what-is-still-conditional)
includes the shared schedule, boundary conversions and generator.
The [QFT guide](docs/qft/README.md) maps the proof,
the compiler, the checks and the open problems.

### Lower bounds

For one-line inputs and separately stored tableaux, the research notes give
arbitrary-depth lower bounds of $\Omega(n\log n\,(\log\log n)^c)$ at
[fixed error](docs/qft/reductions/young-lookup.md) and
$\Omega(n(\log n)^{1+c'})$ for the [exact transform](docs/qft/reductions/young-batch.md),
for some $c,c'>0$ and all sufficiently large $n$. These proofs have not been
formalized in Lean. See the [finite bounds at $n=10{,}000$](docs/qft/reductions/young-parities.md)
for a concrete comparison.

## How the circuit works

The circuit groups positions and images of the permutation at the same
time. At each [grid crossing](docs/qft/hexagon/grid.tex), the change of
basis is an [exterior power](docs/qft/hexagon/minors.tex) of a weighted
Cauchy matrix. The [one-particle circuits](docs/qft/hexagon/circuits.tex)
share the weight calculation and the routing of table lookups.

To restore both tableau indices, the circuit must permute short intervals
of labels in much larger tableaux. It cancels a shared prefix of an
[auxiliary transform](docs/qft/hexagon/recursion.tex). The
[staircase cut](docs/qft/routing/slab-free.md) lets the proof
[charge recursive calls](docs/qft/hexagon/bounds.tex) by the size
of each band.

## Verification and implementation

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

The [exterior compiler](docs/qft/compiler/exterior-compiler.md) implements
one local operation of the grid construction. The [logical resource guide](docs/qft/compiler/qft-resources.md)
gives finite circuit counts for comparison.

The [one-grid estimates](docs/qft/compiler/seed-walk-cost.md) use direct
circuits for the children. Compiling the full recursive circuit and
independently reviewing the proof remain open.

## Run the checks

Use Python 3.13 and [uv](https://docs.astral.sh/uv/). The lockfile
pins the public [Young diagram library](https://github.com/natestemen/yungDiagram)
to the revision used for the branching checks.

```sh
uv sync --locked
uv run --locked python -m pytest -q
python3 docs/qft/hexagon/build.py
```

The last command uses pdfLaTeX to rebuild the [paper and Hexagon source archive](docs/qft/hexagon/submission.md).
The [QFT guide](docs/qft/README.md#checks) lists focused test commands.
The [Lean build and axiom audit](lean/README.md#build-and-inspect) run
separately with Lake.

The default environment covers the full Python test suite. Only the
optional `fourier.circuits.bqskit_counts` adapter needs `bqskit[ext]`.
For a script that calls it, use `uv run --with 'bqskit[ext]' python script.py`.

## Further work

A fixed power saving below $3/2$ on all inputs remains open. The
[rounded rectangle reduction](docs/qft/routing/rounded-target.md)
gives a sufficient next step. The [QFT guide](docs/qft/README.md)
covers the other approaches, including [bounded displacement](docs/qft/growth/bandwidth.md),
[small residual diagrams](docs/qft/growth/core.md), [signed words](docs/qft/routing/uniform-words.md)
and [spin representations](docs/qft/alternatives.md#spin-factorization-and-terminal-exchanges).

## Research notes

- [Results and evidence](RESULTS.md) connects each QFT construction to its
  proof, numerical checks or compiled circuit. The [induction notes](NEW_METHODS.md)
  give the derivations and precision audits.
- [Branching matrices](docs/a-matrices.md) covers the reference constructors,
  exact parity split and coherent overlap encoding for one-box crossings.
- [Alternative QFT reductions](docs/qft/alternatives.md) covers crossed
  recoupling, spin, matching and lower bounds.
- [Graph-isomorphism measurements](gi/README.md) tracks the
  separate hidden-swap and joint-detector experiments.
