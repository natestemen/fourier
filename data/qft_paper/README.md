# The paper's recursive QFT schedule in Qualtran

The proof picks $M=2^{70}$ and takes direct bases for widths less than $M$.
[RRZ v1.0.0](https://github.com/joelrajakumar/QFT-for-S_n-resource-estimate/tree/v1.0.0)
accepts inputs through $10^{12}$. **The first recursive Fourier call is
outside the range of RRZ's estimator.** The two figures therefore answer
different questions.

* [comparison.csv](comparison.csv) compares against unmodified RRZ at 45
  sizes. We reran `snqft.costs.estimate(n, 1e-3)` and matched all 39
  previously archived denominators exactly. The additional points are
  255, 256 and powers of ten from $10^9$ through $10^{12}$.
* [scaling.csv](scaling.csv) exercises the recursive graph through $2^{180}$
  with the proof's split and error allocation. It includes non-powers of
  two and the two integers just before the first and second splits.
  No RRZ numbers are extrapolated.

## What the exponent measures

For endpoints $x,y$ the effective exponent is
$\log_2(C(y)/C(x))/\log_2(y/x)$ using integer Toffoli-class estimates $C$.
The last column counts costs incurred **locally** at recursive stable
exchanges throughout the graph, excluding their descendants.

| Range of $n$ | Effective exponent | Stable exchange share at right endpoint |
|---|---:|---:|
| $2^{20}$ to $2^{65}$ | 2.633 | 0% |
| $2^{70}$ to $2^{120}$ | 1.550 | 0.18% |
| $2^{120}$ to $2^{140}$ | 1.638 | 65.74% |
| $2^{140}$ to $2^{150}$ | 2.007 | 98.70% |
| $2^{150}$ to $2^{160}$ | 1.708 | 99.62% |
| $2^{160}$ to $2^{170}$ | 1.594 | 99.75% |
| $2^{170}$ to $2^{180}$ | 1.557 | 99.79% |

Across the full recursive interval the exponent is **1.627**. A split at
$M^2$ adds a third Fourier level. In this range the mixed ribbon costs
overtake the original Fourier regions. In particular the width cap
$\min(w,Z)$ initially grows as $b/M$ at fixed $M$. For large enough
$b$ at fixed $b/N$ it grows as $\sqrt b$. The first sampled calls with
exceptional ties occur at $2^{145}$ and add active exchanges. The spike
in the data falls away as the exchange costs settle into the slower
growth regime.

The theorem is an upper bound $O_M(n^{3/2}D^5)$ with
$D=12+\lceil\log_2(n+1)\rceil$ here. It allows large constants and
changes in slope. Dividing out $D^5$ gives an exponent of **1.519**
over the last interval. The column `normalized` reports $C/(n^{3/2}D^5)$.
It changes by a factor of about 1.14 over that last interval. These
finite differences are a consistency check and cannot establish a limit.
The largest instance has 537,206 distinct subproblems. All calls count
with multiplicity even when the classical calculation reuses a cost.

## Where RRZ runs

The following estimates use the `operator` rows at $10^{-3}$. The
proof's value of $M$ selects our padded one-column base everywhere
in this table. To see recursion at these sizes, a separate sensitivity
test uses **one fixed $M=256$ throughout**, including in the exchange
routine. It reaches five nested Fourier levels by $10^{12}$. The
paper's contraction proof does **not** carry over to this choice.
Neither version wins at any sampled size.

| $n$ | RRZ | $M=2^{70}$ | $M=256$ trial |
|---:|---:|---:|---:|
| 100 | 1.201e8 | 1.045e17 | 1.045e17 |
| 1,000 | 5.101e10 | 7.422e19 | 1.558e21 |
| 10,000 | 2.733e13 | 5.024e22 | 1.431e23 |
| 100,000 | 1.342e16 | 3.143e25 | 1.633e25 |
| 1,000,000 | 6.366e18 | 1.537e28 | 3.762e27 |
| 100,000,000 | 1.346e24 | 3.701e33 | 7.211e31 |
| 1,000,000,000,000 | 3.986e34 | 1.513e44 | 1.786e40 |

These large factors are specific to the modeled circuits. At 10,000
boxes the direct implementation reserves $10^8$ cells. Even a masked
cell is charged the general exterior kernel with capacity 141, 15-bit
coordinates, 256 amplification rounds, 64 angle bits and order 191.
Each cell costs 502,413,934,062,064 class gates. **86.38%** are in
`ExpMass`, evaluating the exponential for every padded node using a
3,056-term Taylor polynomial. The [earlier packed implementation](../qft_qualtran/README.md)
uses a specialized induction base, lookup tables, different walks,
finite splits and different precision choices. Comparing these two
sets of absolute costs changes much more than the recursion depth.
The paper permits other implementations of the bases.

## What is implemented

[`paper_plan.py`](../../experiments/qft_qualtran/paper_plan.py) follows
[the recursion](../../docs/qft/hexagon/recursion.tex) and
[the counting argument](../../docs/qft/hexagon/bounds.tex). The
[Qualtran graph](../../experiments/qft_qualtran/paper.py) represents
every recursive edge, including inverse uses, with its multiplicity.

* **Fourier $F(b)$.** For $b\ge M$, take $w=\lfloor b/M\rfloor$ and
  $s=\lceil b/w\rceil$. Save and restore on two axes with $8s$ Fourier
  and $4s$ action calls of width $w$. The initial permutation only
  needs relabeling. Include $4s$ of each type per rank
  $\lfloor w/i\rfloor$ through the public band count, including
  capacity-one bands. Undo sorting with two $P_{2b}(b)$ calls.
* **Permutations $P_N(b)$ and gathers $G_N(b)$.** The Beneš decomposition
  has input and output switches, two gathers and two half-width
  permutations. Gathers split at $a=2\lfloor b/4\rfloor$ and call one
  exchange of width $\lceil b/2\rceil$ with left width $a/2$.
* **Stable exchanges $B_N(b)$.** Use adjacent generators when
  $b^8\le N^3$ or $b<M$. Otherwise pad the two sides separately.
  Classify the bands by exact integer ceilings of $Z=(N^3b^2)^{1/10}$
  and $L=(Nb^4)^{1/10}$. Omit fixed extreme groups from primary turns.
  For each present extreme charge both virtual sweeps, real-piece
  conversions and one ordinary active exchange with the original
  side capacities. Each ordinary exchange uses four extractions per
  block for saving and restoring and two per rank across $3s-4$ turns.
* **Direct bases.** The one-column construction from the
  [cut lemma](../../docs/qft/hexagon/grid.tex) uses $b^2$ padded cells
  and a separate allowance for preparing the matching. Width one is
  free. Direct actions, gathers and exchanges use their adjacent words.
* **Precision.** The `paper` rows use the manuscript's exponent
  $10+15+\lceil1.5\log_2 n\rceil+\lceil\log_2 R\rceil$ for the local
  tolerance $2^{-\mathrm{exponent}}$. With proof parameters we check
  $T\le16000n^{3/2}$ for the total number of recursive invocations
  and verify every child-weight sum is at most 39/40 of its parent,
  allowing normal floating-point rounding in the weight diagnostic.
  For the trial, reserve at least $11+\lceil\log_2 T\rceil$ bits
  before the local term. The `operator` rows use
  $10+\lceil\log_2 T\rceil+\lceil\log_2 R\rceil$ to match RRZ's
  target directly. The $R$ slots include padded leaves, switch and digit
  counts, and a whole direct Fourier base as one slot. We subdivide that
  slot over its $b^2$ cells. This budgets error assuming the leaf
  contracts and ideal controls. The full compiled channel has not been
  verified.

## Which constants are estimates?

The manuscript gives asymptotic bounds for the local work. We chose
public capacities and explicit coefficients for those bounds. This
is a **Qualtran resource graph** with circuit primitives and analytical
allowances. It has no full wire allocation, end-to-end simulation, or
peak qubit estimate. No rotation-synthesis cost is included in RRZ's
Toffoli-class metric. Our angle model includes a kickback budget and
omits separate synthesis of the fixed resource states.

* Recursive multiplicities and input-dependent integer thresholds are
  determined before any pricing. We add **no** $n^{3/2}$ term to the
  gate counts. The weight function appears only in a diagnostic.
* The two Fourier regions reserve $6sb$ crossings together. The
  model uses the moving-vertex event bound, conversion slots, both
  directions of the event kernels, and the last padded time group.
  In a merge we charge $6w$ mixed pairs per block meeting plus
  extreme-piece capacity. The routing model bisects time and charges
  batches of eight joins per node. The joins use a compact sorted copy
  and 16 scan steps per record. These are engineering choices. In
  particular the full control wiring for the event list, sign logic,
  the number of joins and the cheaper direct one-letter cases could
  change the result.
* [Arithmetic circuits](../../experiments/qft_qualtran/paper_arithmetic.py)
  implement signed multiply-add and restoring division as reversible
  XOR oracles with cleanup. The schedules use these operations for the
  short-factor exponential and rational arctangent of the
  [fifth-power model](../qft_d5/README.md). The tests compare small
  decompositions against Qualtran gate counts and classical results.
  The compact join count is checked against its expanded graph.
* `ands` and `cswap` are circuit charges with modeled repetitions.
  `allowance_class` contains the remaining local CCX-equivalent budgets,
  principally dyadic moments, angle setup, controls and transport.
  They contribute 7.13% of the direct estimate at 10,000 and 14.38%
  of the proof estimate at $2^{180}$. The uncertainty extends to
  multiplicities as well. No bound on the accuracy of those constants
  is claimed.
* `total_class` sums the three preceding columns, equivalent here to
  RRZ's `toffoli + and_bloq + cswap + t // 4`. A second accounting
  strips child costs from each parent and sums the eight disjoint
  `*_base_class` and `*_split_class` columns across the graph.
  `f_depth` counts the base as a level. `max_child_weight` is a ratio,
  independent of precision, measured over all invocations.

## Reproduce

Use the [pinned environment](../qft_optimized/induction.md#reproduction-in-an-isolated-environment)
with Qualtran 0.7.0 and snqft-resources 1.0.0. From the repository root run

~~~sh
d=/tmp/fourier-rrz-v1-0-0
export MPLCONFIGDIR="$d/mpl"
"$d/.venv/bin/python" -m experiments.qft_qualtran.paper_benchmark --verify-rrz
"$d/.venv/bin/python" -m experiments.qft_qualtran.paper_plot
"$d/.venv/bin/python" -m unittest discover -s tests -p 'test_qft_qualtran*.py'
uv run python -m pytest -q tests/test_qft_paper*.py
~~~

The [benchmark](../../experiments/qft_qualtran/paper_benchmark.py)
takes several minutes. Without `--verify-rrz`, it reuses the original
39 RRZ totals and evaluates the six new sizes. The
[plotter](../../experiments/qft_qualtran/paper_plot.py) only needs the
CSVs and Matplotlib to regenerate PNG and PDF copies of
`data/plots/qft-paper-vs-rrz` and `data/plots/qft-paper-scaling`.

For one graph in the pinned environment use

~~~python
from experiments.qft_qualtran.paper import root_call
from experiments.qft_qualtran.paper_benchmark import price
from experiments.qft_qualtran.resources import gates

print(gates(root_call(2**75)))
print(price(10_000, 256, operator=True))
~~~
