# Results for the symmetric-group QFT

The [QFT guide](docs/qft/README.md) follows the two-index transform from
branching amplitudes to circuits. The [two-page note](docs/qft/research-note/young-qft-note.tex)
summarizes the three-halves construction. The [Hexagon preprint](https://hexagonmath.org/2612.10654v1)
accounts for routing, synthesis and workspace. The [PDF](output/pdf/young-qft-hexagon.pdf)
and [LaTeX source](docs/qft/hexagon/main.tex) are also in this repository.

## Gate bounds and verification

Write $T=2+\lceil\log_2(n+1)\rceil$ and
$\Lambda=T+\lceil\log_2(1/\epsilon)\rceil$.

| Construction | Result | Evidence and limits |
|---|---|---|
| [Schedule without slabs](docs/qft/routing/slab-free.md) | $O(n^{3/2}\Lambda^7)$ gates and $O(n\Lambda^6)$ live qubits | The revised routing and recurrence remain outside the Lean verification. |
| [Earlier slab construction](docs/qft/routing/finite-resources.md) | $O(n^{3/2}T^{54}\Lambda^7)$ gates | [Recursive schedule](docs/qft/routing/three-halves.md) with explicit precision and workspace bounds in the draft. |
| [Formal verification](lean/README.md) | Exact two-index transform and grouped grid identities | The [compiled bounds](lean/Fourier/GridCompiled.lean) require local circuit segments and a proof of their total cost. |
| [Lower bounds](docs/qft/reductions/modular-lower.tex) | $\Omega(n\log n)$ gates for unrestricted circuits | [Stronger bounds](docs/qft/reductions/routing-lower.md) use additional assumptions or connectivity restrictions. |

## What has been implemented

The [local exterior compiler](docs/qft/compiler/exterior-compiler.md)
implements finite-word arithmetic. The [gate-level checks](data/exterior_compile_audit.json)
cover small instances.

The [finite resource comparisons](data/qft_comparison/README.md) use two
baselines. The grid's partial Toffoli count exceeds the whole-transform
count [reported by Rajakumar, Rathore and Zhou](data/qft_comparison/published.csv)
at all five sampled sizes through $n=10^6$. Against the
[repository's direct circuit](docs/qft/compiler/seed-walk-cost.md), the
[first sampled size](data/seed_walk_cost.csv) where the grid budget falls
below the direct generator rotations is $n=22{,}500$ at channel error
$10^{-6}$ with axial lookup on both sides.
Both comparisons use one grid. Compiling the entire recursive circuit
remains open.

## Directions that could change the bound

- [Rounded rectangles](docs/qft/routing/rounded-target.md) isolate a sufficient
  target for improving the worst-case three-halves exponent.
- [Equal-frequency signed words](docs/qft/routing/uniform-words.md) reduce
  unrestricted induction to exposing one tableau. The [readout](docs/qft/routing/content-pulses.md)
  and [two-phase reset](docs/qft/routing/cut-phase-pair.md) leave the
  elementary-gate cost of collective evolution open.
- [Bounded displacement](docs/qft/growth/bandwidth.md) and [small residual diagrams](docs/qft/growth/core.md)
  give proposed faster schedules under input promises.

## Supporting work

[Branching matrices](docs/a-matrices.md) covers the reference constructors,
the exact parity split, the cosine–sine counterexample and coherent overlap
encoding. [Induction methods](NEW_METHODS.md) retains the precision
arguments, one-box transport and permutation conversion.
[Alternative reductions](docs/qft/alternatives.md) and [graph-isomorphism measurements](docs/graph-isomorphism.md)
have separate guides.
