# Results for the symmetric-group QFT

The [QFT guide](docs/qft/README.md) follows the two-index transform from
branching amplitudes to circuits. The [two-page note](docs/qft/research-note/young-qft-note.tex)
summarizes the proposed three-halves construction. The [manuscript](docs/qft/hexagon/main.tex)
gives the revised proof and accounts for routing, synthesis and workspace.

## Gate bounds and verification

Write $T=2+\lceil\log_2(n+1)\rceil$ and
$\Lambda=T+\lceil\log_2(1/\epsilon)\rceil$.

| Construction | Result | Evidence and limits |
|---|---|---|
| [Direct induction](paper.tex) | $O(n^{5/2}\Lambda^5)$ gates and $O(n\Lambda^3)$ live qubits | Standalone analytic proof. The [streaming argument](subcubic-qft-theorem.tex) reaches the same exponent by a different route. |
| [Batched induction](docs/qft/routing/finite-resources.md) | $O(n^{3/2}T^{54}\Lambda^7)$ gates | [Recursive schedule](docs/qft/routing/three-halves.md) with explicit precision and workspace bounds in the draft. |
| [Schedule without slabs](docs/qft/routing/slab-free.md) | Proposed $O(n^{3/2}\Lambda^7)$ gates and $O(n\Lambda^6)$ live qubits | The revised routing and recurrence remain outside the Lean verification. |
| [Formal verification](lean/README.md) | Exact two-index transform and grouped grid identities | The [compiled bounds](lean/Fourier/GridCompiled.lean) require local circuit segments and a proof of their total cost. |
| [Lower bounds](qft-optimality-audit.tex) | The exponent $5/2$ is tight for two restricted architectures | These restrictions allow faster methods outside those architectures. The unrestricted lower bound here is $\Omega(n\log n)$. |

## What has been implemented

| Calculation | Recorded result | Reproduction |
|---|---|---|
| Three-box induction | 17,138,782 Clifford+T gates, 76,009 qubits, clean operator error about 0.00506 | [Runner](experiments/direct_induction_gate_probe.py) and [audit](data/direct_induction_gate_M3_b9_c9.json) |
| Full $S_3$ transform | 29,545,004 Clifford+T gates, 76,019 qubits, clean operator error about 0.005074 | [Runner](experiments/full_qft_gate_probe.py) and [audit](data/full_qft_gate_S3_b9_c9.json) |
| Local exterior transform | Finite-word arithmetic and gate-level checks on small instances | [Compiler](docs/qft/compiler/exterior-compiler.md) and [audit](data/exterior_compile_audit.json) |

The two nine-bit prototypes check all six input columns. Their counts
describe those programs. For larger sizes, the [resource guide](docs/qft/compiler/qft-resources.md)
compares direct schedules and [per-degree estimates](data/qft_resources.csv).
The [one-grid comparison](docs/qft/compiler/seed-walk-cost.md) first beats
the direct generator rotations at a sampled $n=22{,}500$ at channel error
$10^{-6}$ with axial lookup on both sides. The [table](data/seed_walk_cost.csv)
uses direct children. Compiling the entire recursive circuit remains open.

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
