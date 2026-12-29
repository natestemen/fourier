# Finite symmetric-group QFT estimates against RRZ

At $10^{-3}$ operator-norm error, **the practical improvement below
10,000 boxes comes from the induction base**. At $n=1,000$ it costs
15.78 billion Toffoli-class gates on RRZ's registers, or 20.28 billion
with one-line input and explicit row-word output. RRZ report 51.01
billion in their machine-readable results. The exchange grid first
comes in under their estimate at **100,000 among the five samples**
when retaining the arithmetic work. The smaller-workspace grid is
still above at that point. No exact crossover is inferred.

| $n$ | RRZ v1 | Optimized induction, native | Optimized induction, row words | Grid, retain | Grid, stream |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 1.201e8 | 6.493e7 | 1.063e8 | 2.367e10 | 2.384e10 |
| 1,000 | 5.101e10 | 1.578e10 | 2.028e10 | 1.020e12 | 1.052e12 |
| 10,000 | 2.733e13 | 8.571e12 | 9.127e12 | 9.232e13 | 1.005e14 |
| 100,000 | 1.342e16 | 4.715e15 | 4.780e15 | 1.172e16 | 1.412e16 |
| 1,000,000 | 6.366e18 | 2.210e18 | 2.218e18 | 2.451e18 | 3.141e18 |

These are **logical resource estimates**. Each column counts a Toffoli,
an AND computed into fresh work or a controlled swap as one. Measurement
and feedforward for uncomputation are available. Public lookup wiring,
construction and erasure are priced. RRZ's approximate lookup swaps
count at four T each. Fixed-angle synthesis is outside RRZ's class
metric. The shared gradient in the grid is separately synthesized and
verified. Two-qubit gates can be much more numerous than Toffolis.
There is no estimate of factory size, latency, error correction or
nearest-neighbor routing.

## What is comparable

* [RRZ Table 2](https://arxiv.org/pdf/2612.17325v1#page=19) is rounded.
  The table above uses unrounded counts from the authors'
  [v1.0.0 release](https://github.com/joelrajakumar/QFT-for-S_n-resource-estimate/tree/v1.0.0).
  All five original call graphs reproduce the bundled counts before
  substitution. [base.csv](base.csv) keeps their exact input and
  output encodings. The [induction note](induction.md) gives the
  new reversible kick, prefix bounds, proof of the Grow error bound
  and [finite address checks](verified_ladders.csv). Prices use
  Qualtran decompositions and the upstream shape-update model.
* [interface.csv](interface.csv) adds a permutation-to-digits adapter
  and prices explicit replacement shape updates, their erasure and
  both row words plus partition. It leaves even the superseded model
  charge inside the base price. The [interface circuits](../../experiments/qft_interface.py)
  are emitted and tested on small instances. The estimates use
  analytical gate allowances for them. RRZ's denominator receives no
  extra charges. The two grid columns have this same external interface.
* [fixed.csv](fixed.csv) uses the original grid layouts. [grid.csv](grid.csv)
  reoptimizes chunk count, particle block and rewind limit. Both add
  construction allowances for routing, boundaries, clock, geometry,
  transfers, controls and cleanup. The [grid note](grid.md) separates
  these from the explicit class counts. A budget below RRZ remains
  conditional on the control and arithmetic estimates. There is no
  emitted end-to-end register allocation or gate trace at these sizes.
* [hybrid.csv](hybrid.csv) tests up to three Fourier grid levels,
  with separate decisions for full chunks and rank-capped bands.
  Its direct alternative is the capacity-controlled induction with
  public axial tables used **inside** the grid. The more economical
  native and row-word variants above are separate alternatives.
  The best nested candidate did not improve the best one-grid layout.
  Direct Young actions are used throughout this earlier comparison.
  The [recursive follow-up](../qft_recursive/README.md) prices arbitrary
  skew permutation actions, both exceptional exchanges and nested grids.

## Workspace and remaining costs

| $n$ | RRZ peak | Induction native peak model | Induction row-word allowance | Streamed star + walk | Retained star + walk |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 23,245 | 22,237 | 66,909 | 49,062 | 205,080 |
| 1,000 | 56,189 | 48,432 | 242,960 | 123,618 | 3,165,379 |
| 10,000 | 303,738 | 289,533 | 1,483,453 | 380,293 | 46,936,306 |
| 100,000 | 2,870,981 | 2,844,896 | 12,238,560 | 1,174,032 | 731,991,592 |
| 1,000,000 | 32,489,225 | 32,427,425 | 124,413,601 | 4,250,693 | 11,584,671,943 |

**The last two columns cover a kernel only.** At a million boxes
the streamed grid still reserves 84,062,216 persistent frontier bits
and 35,995,056 pending bits. Sorting histories, packet and decoder
work, child calls, saved seeds and the conversion banks need additional
space. Streaming groups 1,000 records per clock scan and recomputes
them to clear the packet. Retaining the scans at the winning layout
uses a budget of 1,584,000,000 temporary AND computations per tick.
Timing and logical space remain major obstacles for the grid.

At 10,000 the retained grid's remaining boundary allowance alone
uses 26.8% of its total. The whole estimate is 3.38 times RRZ.
At 100,000 it is 0.873 times RRZ, with about 30% of the total from
unclassified control and construction allowances. At a million the
ratio is 0.385. Young steps in children, star tables and particle
walks account for 30%, 23% and 18% of that budget. Even there the
optimized row-word induction estimate is lower. A natural next
measurement is the cost of the prefix-specific hybrid series inside
the variable-size child, including its CNOTs and live work.

## Reproduction

The earlier [comparison](../qft_comparison/README.md) at `a205106`
is intact. Both the saved-layout run and the historical layout sweep
were repeated before the new work. The five CCX subtotals, layouts
and table qubit counts agreed. Independently synthesized gradients
can change elementary gate totals by a few gates. Use integer arithmetic
when reading the CSVs, since some columns exceed 64 bits.

~~~sh
uv run python -m experiments.compare_qft
uv run python -m experiments.compare_qft --sweep --output-dir /tmp/qft-sweep
uv run python -m experiments.qft_interface > /tmp/qft-interface.csv
uv run python -m experiments.qft_grid --fixed --output-dir /tmp/qft-new
uv run python -m experiments.qft_grid --output-dir /tmp/qft-new
uv run python -m experiments.qft_hybrid --grid /tmp/qft-new/grid.csv --output-dir /tmp/qft-new
uv run python -m pytest -q
~~~

Use the [isolated RRZ environment](induction.md#reproduction-in-an-isolated-environment)
to regenerate `base.csv` and `verified_ladders.csv`. In that environment
run `python -m experiments.qft_growth_check` to check the arithmetic
price envelopes. The ordinary project environment needs no new packages.

The earlier component experiments use the original rounded baseline
and have narrower scopes. Their coefficients should not be added to
the combined grid a second time.

| Study | Results | Module to run with `uv run python -m` |
| --- | --- | --- |
| [Free-child screen and hybrid recursion](../../docs/qft/compiler/recursion-screen.md) | [recursion.csv](recursion.csv) | `experiments.qft_recursion` |
| [Incremental signed logs and streamed star arithmetic](../../docs/qft/compiler/table-tradeoff.md) | [tables.csv](tables.csv) | `experiments.qft_table_tradeoff` |
| [Fused particle reflections](../../docs/qft/compiler/walk-tradeoff.md) | [walks.csv](walks.csv) | `experiments.qft_walk_tradeoff` |
