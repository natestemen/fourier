# How close can the recursive QFT get to RRZ?

**The best grid-based estimate is 2.084× RRZ at 9,999 boxes** across
29 sampled sizes strictly below 10,000. This calculation uses a packed
grid with three chunks and 144 capacity-controlled induction calls,
including inverse uses. A second Fourier grid makes the estimate worse
throughout the sample. The direct induction base is already cheaper
than RRZ and uses none of the new grid algorithm.

All values are estimated Toffoli-class gates at an operator-norm target
of $10^{-3}$. The [reference](reference.csv) is the unmodified
[RRZ v1.0.0](https://github.com/joelrajakumar/QFT-for-S_n-resource-estimate/tree/v1.0.0)
Qualtran estimator at each size. We kept the [previous packed estimates](../qft_qualtran/README.md)
and [previous paper estimates](../qft_paper/README.md) unchanged.

## What a win would require

At 9,999 the [three-chunk grid](grid.csv) costs **41.06 trillion**.
Induction leaves cost 15.28 trillion and Young actions and permutation
controls cost 0.60 trillion. The total is 56.94 trillion against RRZ's
27.33 trillion. A uniform reduction of **52.0%** reaches parity. Even
eliminating every induction call would leave 41.66 trillion. At fixed
leaf widths and precision the new induction circuits cut that part by
17.8%, which saves 5.5% of the total.

A cheaper grid changes the best split. For each of [18 layouts](targets.csv),
let $G$ be the whole grid cost, $R$ the remaining cost and $C$ RRZ.
If $R<C$, a factor $G/(C-R)$ improvement in the grid gives equality.
When $R\ge C$, a free grid is insufficient. All other costs are held
fixed **within each layout** and all children are charged.

| Chunks | Current grid (trillion) | Remaining (trillion) | Grid budget at parity (trillion) | Grid reduction factor |
|---:|---:|---:|---:|---:|
| 2 | 34.65 | 30.08 | infeasible | infeasible |
| 3 | 41.06 | 15.88 | 11.45 | 3.59× |
| 4 | 47.79 | 10.30 | 17.02 | 2.81× |
| 5 | 54.74 | 7.31 | 20.01 | **2.74×** |
| 6 | 61.64 | 5.73 | 21.60 | 2.86× |

The five-chunk layout is the first to reach parity as the grid gets
cheaper. At half the current grid cost the best layout has four chunks
and costs 1.251× RRZ. At one third it has five chunks and costs 0.935×.
These are hypothetical scenarios. The grid includes routing, transfers
and boundary processing as well as arithmetic. For example, the
three-chunk walk and star log table together cost 15.17 trillion,
only 51% of the 29.61 trillion gap. Speeding up just those two
routines cannot close it. At five chunks they cost 23.92 trillion of
the 34.73 trillion that would need to be saved.

## Which recursion is being compared?

The [paper](../../docs/qft/hexagon/bounds.tex) uses $M=2^{70}$, with
direct bases for smaller widths. Its first recursive call is beyond
RRZ's supported range. Here we keep that choice as a control, test a
uniform smaller split, then vary the cutoffs explicitly. The practical
policies make no claim to the proof's asymptotic guarantee.

The [comparison](comparison.csv) records the cheapest layout in each
family at each of 30 sizes, including 10,000 for reference. The rows
below show the counts at 9,999.

| Family | Layout | Trillion gates | / RRZ |
|---|---|---:|---:|
| `base` | Proof split, only the optimized induction base executes | 8.79 | 0.322 |
| `uniform` | $M=256$ at every call as in the previous sensitivity test | 1,693.42 | 61.969 |
| `one` | One grid, all paper Fourier ranks | 61.52 | 2.251 |
| `one_tight` | One grid, tighter Fourier rank capacities | 56.94 | 2.084 |
| `full` | Nested grids, all paper ranks and ribbon exchanges | 180.28 | 6.597 |
| `full_tight` | Nested grids and ribbons, tighter Fourier ranks | 155.97 | 5.708 |
| `expanded` | Nested grids, tighter Fourier ranks, adjacent merges | 128.31 | 4.695 |

* **Uniform split.** [The planner](../../experiments/qft_qualtran/hybrid_plan.py)
  uses the exact `paper_plan.expand` tree for both controls. Integer
  floor division, gather bisections, the exchange cutoff, exceptional
  groups, active exchanges and adjoint calls are unchanged. The packed
  clock may need a larger local bank if the last chunk is short. In
  that case the grid is priced at the full padded capacity while the
  child graph retains its original widths.
* **Finite cutoffs.** For $m$ chunks, pad the public capacity of $F(b)$
  to $m\lceil b/m\rceil$ before taking the paper's floor split. The
  actual size remains $b$. Test 2 through 10, 12 and 16 chunks. `one`
  and `one_tight` take direct actions and stop Fourier recursion at the
  first child. The nested families open a second grid at the largest
  child width, testing 2, 3 and 4 chunks. Split both output permutations
  and their gathers once. Stable exchanges use the paper's true
  $Z,L$ tests and floor division, targeting block widths 4, 8 or 16
  below the Fourier cutoff. Each nontrivial merge uses public fixed
  ports as in the [finite merge model](../qft_recursive/model.md).
  The expanded variant uses controlled adjacent generators for ordinary
  crossings. The extreme-group rules remain active.
* **Ranks and costs.** By default $F$ pays for every public rank
  $\lfloor w/i\rfloor$, including singletons. The packed grid's
  existing allowances only include the tighter ranks. The code adds the
  missing transfers and digit launches and checks the error budget.
  The tighter variants use [`ranked_caps`](../../experiments/slab_crossover.py)
  for Fourier grids. They skip single-row and single-column changes and
  use the area of preceding rows to tighten capacities. All families
  keep the paper rank multiplicities in $B$.
* **Extra probes.** [sensitivity.csv](sensitivity.csv) has a separate
  search at 9,999. Of 23 uniform values of $M$ from 4 to 256, the best
  was $M=108$ at 39.97× RRZ. In a second probe we allowed exchange
  widths as small as one, with a two-chunk inner grid and all paper
  ranks. Width one reduces the ribbon result to 5.66× RRZ. Such blocks
  have no nontrivial internal band change. The main nested search
  keeps the larger widths to exercise those changes.
* **Counting.** The search included 9,246 trials below 10,000 in the
  seven main families. It is a discrete sample. The `trials` column
  counts layouts including controls. `depth` includes induction as a
  Fourier level. For each layout sum `outer`, `inner_grid`, `induction`,
  `young`, `controls`, `index`, `ordinary` and `virtual` to recover
  `total_class`. The other cost fields are diagnostics. In particular,
  `prior_induction` substitutes the previous induction price at the same
  rounded tolerance. `explicit_allowances` counts allowances attached
  immediately to a call. Further modeling assumptions live inside the
  component graphs.

## Circuit coverage and accuracy

[HybridCall](../../experiments/qft_qualtran/hybrid.py) is a Qualtran
resource graph. It includes every forward and inverse child with its
physical multiplicity. The classical search uses compressed integer
sums. We evaluated all 210 selected graphs with `QECGatesCost` and
checked equality to each integer total. The class convention is
`toffoli + and_bloq + cswap + t // 4`. Fixed-angle synthesis stays
outside this metric. Costs use the [existing shared-gradient error
allocation](../qft_recursive/model.md#precision-and-cost-units) of
$1/7$ for the gradient, $4/7$ for root work and $2/7$ for descendants,
with leaf tolerances rounded down to powers of two. The direct root
uses the combined $6/7$ work budget. The exact recursive error
bookkeeping assumes each local circuit meets its promised tolerance.

* [Packed grids](../../experiments/qft_qualtran/grid.py) use the
  existing measured AND lookups, fused walk, clock, mutable windows
  and position circuits. [The large-grid counter](../../experiments/qft_qualtran/extend.py)
  sums the same calls without building constant Clifford masks.
* [Induction](../../experiments/qft_qualtran/hybrid_induction.py) executes
  all levels up to the public capacity even for a size in superposition.
  It uses prefix-specific angle reads, complemented phase kicks,
  enable controls and RRZ's reversible Grow arithmetic with a separately
  selected precision. We retain the previous control, shape and row-word
  allowances. A direct root pays for the input conversion. For context
  `direct_class` in [reference.csv](reference.csv) is the distinct
  [fixed-size induction](../qft_optimized/induction.md) with the same
  interface charges. It cannot be used unmodified on a coherent size.
* [Exchange kernels](../../experiments/qft_qualtran/hybrid_kernels.py)
  implement interlaced log tables for stars, square cells and deletions.
  They keep the full coordinate range on skew shapes. The particle
  walk is a Qualtran graph. The signed sampler, conversion and wedge
  charges include analytical allowances.
* Gate constants for wiring, control, movement and other local work
  remain estimates. The graphs do not specify a complete physical
  circuit, certify channel error end to end or allocate peak workspace.
  The numerical gap is conditional on these models. The exposed data
  include no estimate of an optimized layout outside the search.

## Reproduce

Use [the pinned environment](../qft_optimized/induction.md#reproduction-in-an-isolated-environment)
with Qualtran 0.7.0 and snqft-resources 1.0.0. From the repository root run

~~~sh
d=/tmp/fourier-rrz-v1-0-0
export MPLCONFIGDIR="$d/mpl"
"$d/.venv/bin/python" -m experiments.qft_qualtran.hybrid_benchmark --verify
"$d/.venv/bin/python" -m experiments.qft_qualtran.hybrid_plot
"$d/.venv/bin/python" -m unittest discover -s tests -p 'test_qft_hybrid*.py'
uv run python -m pytest -q tests/test_qft_hybrid_data.py
~~~

The [benchmark](../../experiments/qft_qualtran/hybrid_benchmark.py)
can reuse `--refs data/qft_hybrid/reference.csv`, or rerun just
`--sizes 9999 --output-dir /tmp/qft-hybrid-9999`. The
[plotter](../../experiments/qft_qualtran/hybrid_plot.py) only needs
NumPy, Matplotlib and the saved tables. It writes PNG and PDF copies
of `qft-hybrid-vs-rrz` and `qft-hybrid-target` to `data/plots/`.
