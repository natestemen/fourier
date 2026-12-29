# Finite resource estimates for the symmetric-group QFT

Both comparisons price **one grid** with direct or projected child
transforms. The [recursive algorithm](https://hexagonmath.org/2612.10654v1)
has no end-to-end finite resource estimate here. Its
[proof](../../docs/qft/hexagon/bounds.tex#L199-L214) uses direct bases below
$2^{70}$. That sufficient cutoff leaves the practical choice open.

| File | Baseline | Grid quantities | Target error |
|---|---|---|---|
| [published.csv](published.csv) | Rajakumar, Rathore and Zhou (RRZ), whole transform | Selected Toffolis and table qubits | $10^{-3}$ operator norm |
| [internal.csv](internal.csv) | Repository direct circuit | Clifford+T gate budget and table qubits | $10^{-6}$ channel error |
| [layouts.csv](layouts.csv) | Search results for each comparison | Chunks, particle block size and moves | As above |

## Run the comparison

From the repository root, use the [comparison script](../../experiments/compare_qft.py)
with the project environment. The first command prints the gate counts for the
saved layouts. The second repeats the search and saves all three CSVs separately.

~~~sh
uv run python -m experiments.compare_qft
uv run python -m experiments.compare_qft --sweep --output-dir /tmp/qft-sweep
~~~

Omit `--sweep` to reuse the layouts when writing new CSVs. The
[search](../../docs/qft/compiler/seed-walk-cost.md#4-precision-and-reproducibility)
minimizes the estimated elementary Clifford+$T$ count with ordinary Toffolis
and public angle lookup available. Optimizing the Toffoli subtotal or space
could select different layouts. The saved estimates used
[revision 590d4e5](https://github.com/natestemen/fourier/tree/590d4e52cf03dc4023aa84958f14a3e18b2c7d84).
Gradient synthesis can change the Clifford+$T$ counts by a few gates.
Read gate counts as integers. Some exceed the signed 64-bit range.

## Published baseline

[RRZ, Appendix B, Table 2](https://arxiv.org/pdf/2612.17325v1#page=19)
gives rounded logical estimates. Each Toffoli, temporary AND and controlled
swap counts as one Toffoli-class gate. The totals exclude Cliffords and
fixed one-qubit rotations. RRZ use measurement for uncomputation and a
different tableau encoding.

The grid uses coherent reversal. Its
[clean operator error bound](../../docs/qft/compiler/seed-walk-cost.md#4-precision-and-reproducibility)
is $7/16$ times the estimator input, so we pass $2/875$ for a target of
$10^{-3}$. The five CCX columns count Toffolis in the star and signed
tables, Young rotations in the grid actions and child transforms, and
uniform particle walks. The walk count recovers the explicitly priced
Toffolis by differencing the 15-gate and 9-gate prices and adding the
phase kickback Toffolis separately.

The subtotal omits routing, boundary conversions and other work, including
the rest of the children. The table qubit budget is the larger of the two
table requirements and excludes other live registers. The separate
Clifford+$T$ share records how much of that budget the selected routines
cover. It cannot be used to extrapolate missing Toffolis proportionally.

## Repository baseline

Both circuits use the [same compiler options](../../docs/qft/compiler/seed-walk-cost.md).
Comparing two upper estimates alone cannot establish a gate advantage.
When `grid_over_direct_rotations` is below one, the selected direct
circuit's Young rotations alone exceed the entire grid budget. The first
sampled win at $n=22{,}500$ applies only to this comparison. The crossover
against RRZ remains open.
