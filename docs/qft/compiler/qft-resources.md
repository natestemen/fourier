# Logical resources for the symmetric-group QFT

The answer depends on the input and output encoding, precision and
implementation. The information minimum is $\lceil\log_2(n!)\rceil$
qubits because the transform distinguishes $n!$ orthogonal inputs.
A circuit may use many more qubits for padded words and clean scratch.

| Implementation | What the numbers mean | Per-degree data |
| --- | --- | --- |
| [Compact synthesis](compact-qft-resources.md) | Explicit circuits at minimum width, with arbitrary one-qubit gates. The padded operators were checked numerically up to global phase. Inputs and outputs are integer ranks. | [1–5](../../../data/compact_qft_resources.csv) |
| [Nine-bit prototype](prototype-resources.md) | Counts from the original emitter's repeated blocks and allocator with transversal digits as input. Finite CX counts assume successful synthesis. The arithmetic widths give no common error guarantee. | [1–32](../../../data/prototype_resources.csv) |
| [Direct induction](direct-clifford-cost.md) | Per-template counts plus allowances for a one-line permutation input, two tableau row words and the endpoint as output. Two workspace schedules at the same $10^{-6}$ channel-error target. | [1–10,000 and selected larger sizes](../../../data/qft_resources.csv) |
| [One grid with direct children](seed-walk-cost.md) | Partial workspace and total elementary Clifford+$T$ budgets for selected layouts. The full logical width and two-qubit breakdown remain open. | [Sampled layouts](../../../data/seed_walk_cost.csv) |

All figures are logical. They assume all-to-all connectivity and exclude
device routing, physical error correction, factories and execution time.
A single-qubit gate contributes zero to the two-qubit column. A Toffoli
contributes six CNOTs under [the fixed decomposition](../../../experiments/finite_gate_lowering.py).
Read the Toffoli and CNOT columns as separate views of the same circuit.
The CNOT total already includes the decomposed Toffolis.

## Running the direct estimator

From the repository root, with the project's Python environment active,
use [the resource counter](../../../experiments/qft_resources.py).

~~~sh
python -m experiments.qft_resources 10 100 1000 10000
python -m experiments.qft_resources --epsilon 1e-8 --no-tables 32 64 128
python -m experiments.qft_resources --through 10000 12500 15000 20000 22500 25000 30000 50000 100000 125000 1000000 > data/qft_resources.csv
~~~

The estimator accepts positive degrees and $0<\epsilon\le1/2$. It uses
the [direct channel precision rule](direct-clifford-cost.md#precision)
and [normalized CORDIC option](normalized-angles.md). It can use
[public axial words](../../../experiments/axial_lookup.py) if their
elementary gate price wins. The table decision optimizes that earlier
gate comparison, with no guarantee of minimizing CNOTs. The CSV records
the selected policy in `axial_table`. The phase gradient must pass the
existing integer certificate. At extreme precision synthesis or certification
can fail, in which case there is no estimate. Keep the counts as integers
when reading the data. Several exceed $2^{53}$ and some exceed $2^{64}$.

### Reading the estimates

* `qubits_reserved` counts simultaneous banks in the
  [specified layout](direct-workspace.md). `qubits_upper` includes the
  extra local allowance wherever it affects the peak. Both include the
  input, output and work. No sum of workspaces across successive stages
  enters this peak.
* `toffoli_counted` and `cnot_counted` count the rotation templates,
  arithmetic, control networks, branch scans, reflections and reversible
  sorts. The corresponding `_upper` fields add the
  [bookkeeping allowance](direct-overhead.md#bookkeeping-allowance) for
  converting the input, preparing corner records, updating the endpoint
  and clearing the cached columns. The sorts within those tasks are already
  in the counted subtotal.
* The same fields with `stream_` use one weight or angle tape at a time.
  The unprefixed schedule keeps all histories for one level. Both retain
  the same numerical words throughout amplification and reverse all work.

Across $2\le n\le 10{,}000$, the lowest ratios of counted subtotal to
budget are 98.884% for CNOTs and 98.958% for Toffolis with retained
histories, both at $n=24$. With streaming they are 99.324% and 99.375%,
both at $n=112$. Those ratios quantify how much of the planned circuit
has a template count. They provide no statistical confidence interval
for a different implementation. In particular, there is no end-to-end
emitted direct circuit at these precisions. Changing the encoding, gate
library, arithmetic or scratch schedule can change the counts substantially.

### Example budgets at channel error $10^{-6}$

| $n$ | Retained qubits | Streamed qubits | Retained Toffoli | Streamed Toffoli | Retained CNOT | Streamed CNOT |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 744,402 | 82,722 | 3,775,188 | 6,945,066 | 43,548,337 | 82,018,501 |
| 100 | 2,901,340 | 135,409 | 363,792,433 | 552,297,009 | 3,837,126,905 | 5,983,867,277 |
| 1,000 | 43,632,665 | 941,641 | 101,302,019,720 | 130,642,070,112 | 1,481,266,510,574 | 1,796,433,468,216 |
| 10,000 | 906,322,724 | 11,489,757 | 51,388,163,803,436 | 55,289,778,269,570 | 1,915,589,344,693,082 | 1,956,728,611,960,400 |

At $n=10{,}000$ the retained weight tape alone takes 856,436,992 qubits.
Streaming reduces total peak width by a factor of 78.9 while increasing
the CNOT budget by 2.15% and the Toffoli budget by 7.59%. At $n=10$ the
CNOT increase is 88.3%. The relative cost falls as repeated Young
generator calls account for a larger share of the circuit.

## Counting the rotation work

At level $m$, let $c=2\lceil\sqrt m\rceil+1$,
$K=\operatorname{pow2}(\lceil\sqrt{2m}\rceil+1)$ and
$D=\operatorname{pow2}(m+1)$, rounding up to powers of two.
The [kernel counter](../../../experiments/direct_kernels.py) charges

* $c(m-1)$ Young angle computations and their adjoints,
* $K-1$ branch angle computations and their adjoints,
* $c[(m-1)+(K-1)+D]$ controlled kickbacks, including attenuation.

The kickback uses $6(p+2)+2$ CNOTs and $4p+6$ Toffolis for $p$ angle
bits. We use the same controlled template on public words with fixed
zero and one wires. The phase gradient is prepared and erased once per
transform. The [non-rotation counter](direct-overhead.md) charges the
corresponding controls and data movement. The terminal trivial group
has no rotation, Toffoli or CNOT cost.

When streaming, compute, XOR the result to fresh wires and reverse
the computation. Repeat the same operation after the last read to erase
the copy. Relative to retaining a forward tape and applying its adjoint
once, each streamed word adds another forward and reverse computation
and two copies. This adds $2K(b+1)$ CNOTs for leaf copies and
$2(K-1)(p+1)$ for branch copies per level, in addition to the repeated
arithmetic. Every kickback sees the same word, so the precision allocation
is unchanged. The unitary adjoints restore scratch without measurement.

The [kernel checks](../../../tests/test_direct_kernels.py) compare the
breakdown with actual gate emission, lowering and ungrouped level sums.
The [report tests](../../../tests/test_qft_resources.py) check the stream
increment, column arithmetic and sample regeneration.

## Limits for the faster algorithm

The $\widetilde O(n^{3/2})$ recursive proposal still has no complete
finite logical-qubit and CNOT count. For example, the sampled one-grid
layout at $n=10{,}000$ with axial lookups and standard Toffolis has
`mass_bits` of 50,640,232 for its table workspace. Its `grid_upper`
of 4,752,879,839,622,790 includes one-qubit gates. Neither field gives
the full resource pair requested here. The existing crossover in
[the grid comparison](seed-walk-cost.md) uses a different metric and
cannot be read as a two-qubit crossover.
