# A cheaper grid for the recursive symmetric-group QFT

At 9,999 boxes the lowest estimate in this search is **21.91 trillion
Toffoli-class gates**, 19.8% below RRZ's 27.33 trillion. The six-chunk
grid costs 16.17 trillion, down from 61.64 trillion at the same split
(**3.81×**). All 264 induction calls, the Young actions and the other
non-grid charges still cost 5.73 trillion. We only changed the root
grid. This remains substantially more expensive than running the
[optimized direct base](../qft_hybrid/README.md) on its own.

These are resource estimates with large workspace and some analytical
allowances. The comparison targets operator-norm error $10^{-3}$ and
uses the [RRZ v1.0.0](https://github.com/joelrajakumar/QFT-for-S_n-resource-estimate/tree/v1.0.0)
class convention. It does not establish a hardware advantage or a
certified end-to-end error bound.

## The finite comparison

The [previous target](../qft_hybrid/targets.csv) for five chunks was a
2.735× grid reduction. With that split at 9,999, the grid falls from
54.74 to 17.63 trillion even with fixed dyadic bands (3.10×). The
balanced schedule takes it to 14.78 trillion (3.70×). Adding the same
7.31 trillion of non-grid work gives 24.95 and 22.09 trillion.
Changing the split to six moves work from the children to the grid
and saves a further 0.19 trillion. Comparing the best old *full*
estimate at three chunks to the best new one gives 56.94 / 21.91,
or 2.60× overall. All speedups in the CSV use matching splits.

Full transform estimates in trillions of Toffoli-class gates follow.
Each schedule selects its own best tested split.

| $n$ | Fixed bands | Balanced | RRZ | Balanced / RRZ |
|---:|---:|---:|---:|---:|
| 7,000 | 11.75 | 10.43 | 9.46 | 1.102 |
| 7,500 | 13.29 | 11.91 | 12.08 | 0.986 |
| 8,000 | 15.44 | 13.72 | 14.17 | 0.968 |
| 8,192 | 16.40 | 14.61 | 16.00 | 0.913 |
| 9,000 | 20.13 | 17.90 | 20.20 | 0.886 |
| 9,999 | 24.95 | 21.91 | 27.33 | 0.802 |

Of 29 [sampled sizes](comparison.csv) strictly below 10,000, 20
beat RRZ. The first sampled wins are 7,500 for balanced and 8,900
for fixed. Rounding, register widths and the selected layouts cause
jumps. The sample does not locate an exact or permanent crossover.

## Where the six-chunk savings come from

| Related grid charges at 9,999 | Old trillion | New trillion |
|---|---:|---:|
| Star logs | 10.412 | 5.088 |
| Particle walks | 17.767 | 6.474 |
| Clock, pending hits and moving data inside the sweep | 12.635 | 0.702 |
| Endpoint routing, positions, adapters and indices | 7.227 | 2.199 |
| Strip work and transfers | 7.423 | 0.617 |
| Placements and signed tables | 0.492 | 0.492 |
| Remaining geometry, controls and launches | 5.689 | 0.601 |

These groups reconcile the [old breakdown](../qft_hybrid/grid.csv)
and [new layouts](layouts.csv). Some operations move between groups.
The old elementary gate residual included toggle merges and scalar
control, which now appear in strips and commands. Several savings
come from replacing loose estimates with new construction budgets.

* **Fewer ticks.** The old schedule pays 483,025 ticks with 32 particle
  slots each. The new one pays 165,180 ticks per region with 22 slots,
  or 330,360 ticks total. A branch with few crossings still pays every
  clock tick. The error check uses the original cell bound of 357,961.
* **Cheaper ticks.** At padded capacity 10,002 the 141-mode,
  49-bit [star](../../experiments/qft_qualtran/lean_star.py) uses
  15,402,889 temporary ANDs per tick, down from 21,555,781. Pair
  indices measured from opposite ends give tighter gap ranges.
  The log lookup uses Boolean monomials and the same fixed-point words.
  [Binary and ternary intervals](../../experiments/qft_qualtran/lean_walk.py)
  lower amplification from 16 rounds to 13. The price per particle
  falls from 1,149,433 to 890,823. The walk falls back to the old
  version if the extra trit rotation would exceed the prior error
  coefficient. [Cell geometry](../../experiments/qft_qualtran/lean_geometry.py)
  uses a shared read of the unchanged neighbors and two conversions.
* **Direct access to stored vertices.** The [router](../../experiments/qft_qualtran/lean_route.py)
  materializes the sparse path, so repositioning between lines needs
  no extra clock ticks. Saved shapes determine all command records.
  A public block of $L$ ticks accesses at most two intervals covering
  at most $L+4$ vertices including neighbors. With aligned pages of
  $\max(1,L/4)$ vertices, at most eight pages intersect the requests.
  Merge sorted page IDs upward and compact the matching pages at each
  descent. Reverse the actual swaps after each child finishes, even
  when payloads have changed. Blank middle vertices and held
  particle lists survive multi-tick cells. Tests compare this
  schedule with mutable direct access in both sweep directions.
* **Boundary work.** Stable compaction and sorted joins replace the
  all-pairs transfer between occupied positions and padded slots.
  [Strip and support budgets](../../experiments/qft_qualtran/lean_boundary.py)
  count a reversible interval gather, sparse toggle operations,
  rank conversion and retained controls. Logged decisions can be
  undone from unchanged sources. Only private ANDs use measured
  uncomputation. Mutable switches are paid on the return path too.

## Balanced schedules and what is fixed

The [clock construction](../../experiments/qft_qualtran/tight_clock.py)
has a basis-state reference and a proof of the public tick bound.
Each saved shape selects a partition into complete-row bands by
minimizing an integer score. Every candidate respects the original
ranked Fourier capacities and the vertical strip histogram. Horizontal
row capacities stay fixed. The pair cost in one direction is the
number of columns of one band times the number of rows of the other.
The reverse direction interchanges those roles. Sorting the ratio
of those costs permits a single cut balancing the regions. This
gives a common ordering for both readings, the initial relabelings,
and the final unsorts. Both seed lists remain available for erasure.
The clock depends only on those immutable shapes, never on an
intermediate quantum state or on which matches are pending.

The offline linear program suggests distributions on band partitions.
Integer weights certify a bound on the best candidate for every column
height. No randomness or coherent linear program is required. The
[certificates](certificates.csv) record the support of the distributions,
weights, exact ratios and resulting caps for the three checked winners.
The cost includes choosing bands, ordering, ranking and resolving ties.
Both regions use the same choice and the same particle block size.
Candidates exceeding the prior total cell cap are discarded.

[LeanGrid and Transform](../../experiments/qft_qualtran/lean_grid.py)
reuse the [tight hybrid layout](../qft_hybrid/README.md), including the
input/output conventions, padded last chunk, descendants, adjoints and
shared-gradient allocation. The target is $10^{-3}$ at the original
input size. Costs pay for full public capacities. The practical cutoff
opens one Fourier grid and uses the optimized induction base on all
smaller Fourier calls. This experiment makes no claim about the
asymptotic behavior of that finite cutoff.

We searched four, five and six chunks at every size and three through
eight at 9,999. Fixed bands test public block sizes from 8 through
$\min(K,40)$ independently per sweep. Balanced schedules test 12, 16,
18, 20, 22, 23, 24, 26, 28, 30 and 32 up to $K$. The small directory
setup is omitted during block selection, then charged in all totals.
The [full table](layouts.csv) retains both families and all tested
splits. The [reference rows](../qft_hybrid/reference.csv) are unchanged.

## Limits and checks

The [audit](audit.csv) repeats RRZ's own estimator and the native
Qualtran graph traversal for each schedule's winning split at 7,500,
8,192 and 9,999. Integer counts agree with
`toffoli + and_bloq + cswap + t // 4`. Fixed rotations are separate.
Some graph leaves represent budgets. Pass multiplicities, page controls,
the adaptive ordering, some boundary logic and the inherited descendant
allowances remain analytical. Scalar and launch terms keep the previous
15 elementary gates per class unit, rounded up. The graph counts do
not certify a complete wire-level implementation, total T count,
two-qubit gate count, or peak logical qubits.

The workspace tradeoff is large. For the six-chunk winner, sparse
vertex storage alone uses 90,262,560 bits. One retained endpoint sort
has a local Qualtran qubit count of **39,338,367,680** including its
private tape. RRZ reports **303,715** qubits for the entire transform.
The local count describes this particular implementation. It is neither
a lower bound on alternative circuits nor a peak allocation for ours.
Reducing that memory while preserving the gate advantage remains open.

At 9,999 the margin is 5.42 trillion. Doubling all grid costs except
star logs and particle walks would raise the full estimate to 26.52
trillion, still below 27.33 trillion. This sensitivity check holds
the arithmetic and descendants fixed. The same stress test loses at
7,500 and 8,192. None of these comparisons represents a timing result.

## Reproduction

Use the [pinned environment](../qft_optimized/induction.md#reproduction-in-an-isolated-environment)
with Qualtran 0.7.0 and snqft-resources 1.0.0. From the repository root run

~~~sh
d=/tmp/fourier-rrz-v1-0-0
export MPLCONFIGDIR="$d/mpl"
"$d/.venv/bin/python" -m experiments.qft_qualtran.lean_benchmark --jobs 3
"$d/.venv/bin/python" -m experiments.qft_qualtran.lean_audit
"$d/.venv/bin/python" -m experiments.qft_qualtran.lean_plot
"$d/.venv/bin/python" -m unittest discover -s tests -p 'test_qft_lean*.py'
uv run python -m pytest -q tests/test_qft_tight_clock.py tests/test_qft_lean_data.py tests/test_qft_hybrid_data.py
~~~

For a short run use `--sizes 9999 --output /tmp/qft-grid` on the
benchmark and `--sizes 9999 --folder /tmp/qft-grid` on the audit.
The plotter reads the saved data and writes `data/plots/lean_grid.png`.
