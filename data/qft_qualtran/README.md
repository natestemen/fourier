# Pricing the packed Young grid in Qualtran

At 9,999 boxes the outer grid comes to **34.64 trillion Toffoli-class
gates**, 14.7% below the [previous estimate](../qft_recursive/outer.csv)
of 40.60 trillion. RRZ's **entire transform** costs 27.33 trillion.
The isolated grid still needs a further 21.1% reduction to reach that
number with all descendants free.

The [extended comparison](#beyond-one-million-boxes) reaches 100 million
boxes. The choice of outer split changes which transform is cheaper there.

The [Qualtran code](../../experiments/qft_qualtran/grid.py) prices
the finite packed realization with log tables and the fused walk.
The construction in the [updated theorem](../../docs/qft/hexagon/main.tex)
uses different weight and lookup routines. See the
[comparison of the two approaches](../qft_d5/README.md). The finite
splits here give no guarantee of asymptotic scaling.

## Matched layouts

Each entry is a multiple of unmodified [RRZ v1.0.0](https://github.com/joelrajakumar/QFT-for-S_n-resource-estimate/tree/v1.0.0)
at the same $10^{-3}$ operator error target. We ran their `snqft.costs.estimate`
at all 18 original sizes and checked the exact integer denominators. The
[outer grid](outer.csv) omits every smaller transform and action.
The [recursive comparison](recursive.csv) keeps them. None of the 15
sampled sizes strictly below 10,000 beats RRZ, even in the outer column.

| Boxes | Outer only | One grid with children | Full, adjacent merges | Full, mixed ribbons |
| ---: | ---: | ---: | ---: | ---: |
| 100 | 62.19 | 69.08 | 183.67 | 197.75 |
| 1,000 | 7.55 | 9.94 | 27.41 | 31.00 |
| 5,000 | 2.19 | 3.30 | 7.62 | 9.16 |
| 8,192 | 1.34 | 2.28 | 4.97 | 6.16 |
| 9,999 | 1.268 | 2.199 | 4.943 | 5.989 |
| 10,000 | 1.268 | 2.199 | 4.942 | 5.988 |
| 100,000 | 0.507 | 0.729 | 1.469 | 1.815 |
| 1,000,000 | 0.228 | 0.361 | 0.594 | 0.743 |

We kept the split, clock, error allocation, input and output assumptions
of the [archived policies](../qft_recursive/detail.csv) and
[large follow-ups](../qft_d5/large.csv). Each family had its own
optimization objective. At 9,999 the outer-only split has two chunks,
the single-grid tree has three, and full recursion has six. For the
last of these, the root costs 61.63 trillion, 48 smaller grid calls
cost 48.51 trillion together and the remaining work costs 24.94
trillion. The resulting 135.07 trillion replaces 156.65 trillion.
The script checks both previous grid totals before substituting the
new counts at each call's allocated precision. The other terms,
including induction leaves and skew permutation work, are unchanged.
No new layout search was used to select these results.

## Beyond one million boxes

We extended the full recursion with adjacent merges to 100 million boxes.
The [main curve](extended.csv) keeps the ten chunks used at one million.
A [second run](sensitivity.csv) uses twenty chunks at seven sizes. We
ran RRZ v1.0.0 directly for each comparison, with the same error target.
The points are calculated estimates. We did not fit a scaling exponent.

| Boxes | Full recursion, 10 chunks / RRZ | Full recursion, 20 chunks / RRZ |
| ---: | ---: | ---: |
| 1,000,000 | 0.594 | 0.514 |
| 2,000,000 | 0.559 | 0.396 |
| 5,000,000 | 0.586 | 0.318 |
| 10,000,000 | 0.655 | 0.288 |
| 20,000,000 | 0.782 | 0.290 |
| 50,000,000 | 1.048 | 0.330 |
| 100,000,000 | 1.303 | 0.374 |

At 100 million, doubling the split increases the outer grid from
$4.01\times 10^{22}$ to $6.84\times 10^{22}$ class gates. It also
halves the largest direct subproblems. The total direct induction
charge falls from $1.70\times 10^{24}$ to $4.26\times 10^{23}$.
Induction accounts for 96.9% of the ten-chunk estimate and 84.7% of
the twenty-chunk estimate. This explains why the full cost ratio
turns up while the isolated grid ratio continues to decrease.

For ten chunks the ratio goes from 1.018 at 150,000 to 0.952 at
175,000, and from 0.953 at 40 million to 1.006 at 45 million.
Those observations bracket changes in ordering for that split.
Neither an exact crossover nor an optimal split is established.
Twenty chunks are cheaper than RRZ at all seven sampled sizes.

The [extended counter](../../experiments/qft_qualtran/extend.py)
keeps the two-way inner split and existing cutoff rules. With $m$
outer chunks the direct Fourier cutoff is $\lfloor(n-1)/m\rfloor$.
It evaluates all public block and rewind choices for the same clock
objective. It sums the existing class charges, skipping generation of
Clifford masks and gradient synthesis that cannot affect this metric.
The [table counter](../../experiments/qft_qualtran/large_tables.py)
groups lookup bounds with identical AND costs and reuses diagonal sums
for the signed tables. Frontier merge and compaction ANDs are counted
by network size. The rest of the grid uses the same Qualtran components
and analytical allowances. Regression tests match the original full
totals exactly at 100,000 and one million. The extended CSVs give
`induction` as a subset of `unchanged_non_grid`, already included in
`total_class`. All large gate totals use Python integers.

## Which gates were counted?

The [Qualtran graph](../../experiments/qft_qualtran/grid.py) contributes
**22.15 trillion** (63.9%) in the two-chunk example. It combines
decomposable operations with modeled multiplicities. The other **12.49
trillion** are explicit analytical allowances outside that graph.
The change in price combines different circuits, measurement-assisted
cleanup and replacing conservative budgets. It does not measure a
speedup of an emitted full QFT.

| Component at 9,999 | Trillion class gates | How it is counted |
| --- | ---: | --- |
| Fused particle walk | 6.779 | Proposal, selection and correction oracles, plus a launch and reflection schedule |
| Star logs | 3.967 | Interlacing, signed gap lookups and accumulation |
| Moving frontier and endpoints | 3.888 | Mutable windows, symmetric differences and endpoint moves |
| Slot adapters | 3.645 | Four masked transfers per candidate pair |
| Position joins | 2.457 | 512 sort and scan passes at padded capacity |
| Directory, decoding and pending hits | 1.415 | Both regions, including idle ticks and rewinds |
| Strip traversal and deletion | 4.697 | Previous allowance |
| Transfers | 4.253 | Previous allowance |
| Geometry, scalar controls, toggles and launches | 2.695 | Remaining elementary allowance divided by 15 |
| Signed tables, placements and indices | 0.848 | Previous allowances |

The largest two allowances are strip traversal and transfers. Together
they exceed the 7.32 trillion gap between this isolated grid and RRZ.
The largest individually priced subroutine is the particle walk.

### Execution and accounting

* [Boolean oracles](../../experiments/qft_qualtran/boolean.py) use a
  private compute, copy and reverse circuit. The inputs and public
  words use little-endian bit order internally. Each Boolean product
  is a Qualtran temporary AND followed by a CNOT into its destination.
  Reverse the CNOT before applying the AND adjoint. For a retained
  read, keep the private computation open through uses that preserve
  the sources and copied fields, then uncopy and reverse. A mutable
  window pays for the forward and inverse circuits separately.
* [StarLogs](../../experiments/qft_qualtran/logs.py) prices each
  rank-dependent gap bound, including the option to factor out a power
  of two before the lookup. [Directory and Decode](../../experiments/qft_qualtran/decoder.py)
  implement the two packed clock tables and the public-tick queries.
  [Window and Difference](../../experiments/qft_qualtran/frontier.py)
  implement the bank accesses and Maya-list operations. The
  [boundary primitives](../../experiments/qft_qualtran/boundary.py)
  implement the sort, scan step, masked transfer and hit tree.
* The [particle oracles](../../experiments/qft_qualtran/walk.py)
  form the dyadic cumulative distribution, select an interval, and
  test the ratio, constant and grouped correction coins. The
  [walk graph](../../experiments/qft_qualtran/particle.py) counts
  $t+1$ column openings and $2t+1$ launches following the
  [fused schedule](../../docs/qft/compiler/walk-tradeoff.md).
  Public rank preparation, validity and enable logic still use
  operation budgets. The grid uses 186,647 ticks, 32 slots per tick,
  four rewind moves and 47 log bits in the two-chunk example.
* The [boundary model](../../docs/qft/compiler/seed-walk-cost.md)
  still reserves 512 passes on the next power of two at least $8n$,
  16-word records, 20 two-word segmented scan steps per record and
  four adapter visits per slot-position pair. These are capacity
  assumptions. Neither their exact multiplicities nor the complete
  boundary wiring have been derived from an end-to-end circuit.
* `QECGatesCost` supplies the gate vector. The class metric is
  `toffoli + and_bloq + cswap + t // 4`, checked against RRZ's own
  function. Measurement-assisted AND erasure costs zero class gates.
  Fixed rotations stay separate. For this graph `t` is zero and the
  rotations come from controlled Hadamards. `graph_t_budget` assigns
  four T gates per AND, seven per Fredkin or Toffoli and two per
  controlled Hadamard. It excludes the remaining allowances.
  Qualtran's Clifford count does not isolate the two-qubit count.
* `Tick`, `Frontier`, `ParticleWalk`, `Positions` and `OuterGrid` are
  resource call graphs. They have no global wire allocation, simulation
  or new proof of accumulated error. The arithmetic, repeated operations
  and original precision choices are tested separately. This remains a
  hybrid estimate. The earlier elementary conversion survives only in
  `other_ct_class`, including the full scalar control budget even where
  it may overlap the new clock. The ratios are estimates, with no
  lower-bound guarantee.

## Workspace

The CSV gives individual circuit allocations, including ports, work and
retained products. They can overlap in time. A whole-transform peak is
unavailable. For scale, RRZ reports 303,715 peak logical qubits at 9,999.

| Component at 9,999 | Logical qubits |
| --- | ---: |
| Star table | 52,379,386 |
| Tick decoder | 14,480,753 |
| Directory with one column of scratch | 21,948,063 |
| Sort retaining all Boolean products | 7,012,875,520 |
| Sort retaining one decision per comparator | 76,153,343 |

The directory recomputes each column scan to erase its output and
uses constant division for the rewind count. The earlier all-history
prototype used 25.31 billion qubits. Both sorting modes implement
the same sorted-copy oracle. The compact variant uses a clean
comparison and real Fredkins in both directions. At 9,999 it raises
the outer estimate to 37.01 trillion, or 1.354 times RRZ.
`compact_total_class` changes only the sort. All recursive rows use
the cheaper gate count with retained products.

## Reproduce

Use the [pinned RRZ environment](../qft_optimized/induction.md#reproduction-in-an-isolated-environment)
with `snqft-resources==1.0.0` and `qualtran==0.7.0`. From the repository root
run the following.

~~~sh
d=/tmp/fourier-rrz-v1-0-0
export MPLCONFIGDIR="$d/mpl"
"$d/.venv/bin/python" -m experiments.qft_qualtran.benchmark --verify-rrz
"$d/.venv/bin/python" -m experiments.qft_qualtran.extend
"$d/.venv/bin/python" -m experiments.qft_qualtran.extend --sensitivity
"$d/.venv/bin/python" -m unittest discover -s tests -p 'test_qft_qualtran.py'
"$d/.venv/bin/python" -m experiments.qft_qualtran.plot
uv run python -m pytest -q tests/test_qft_qualtran_data.py
~~~

The [plotting script](../../experiments/qft_qualtran/plot.py) needs only
Matplotlib and the archived CSVs. It writes PNG and PDF figures to
`data/plots/`. The main figure compares the full recursion with adjacent
merges (`full_ladder`) against RRZ. Separate figures isolate the outer
grid and compare the two splits above one million. Below 1× our estimate
is cheaper. The extension commands also support custom sizes, for example
`--sizes 2000000 --output /tmp/qft-2m.csv`.

To repeat a subset, append `--sizes 9999 --output-dir /tmp/qft-9999`
to the benchmark command. Omitting `--verify-rrz` uses the checked-in
denominators. Integer totals can exceed signed 64-bit range.

For an individual graph in the same environment use

~~~python
from experiments.qft_qualtran.grid import OuterGrid, gates

grid = OuterGrid(9999, 2)
print(gates(grid))
print(grid.breakdown())
print(grid.allowances())
print(grid.total())
~~~

The [circuit tests](../../tests/test_qft_qualtran.py) compare small
Qualtran decompositions with their gate vectors, test cleanup and dirty
targets, and compare larger wire traces against the independent clock,
log and coin references. [Data tests](../../tests/test_qft_qualtran_data.py)
reconcile graph counts and replacements in every row without Qualtran.
