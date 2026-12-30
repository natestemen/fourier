# Grid QFT and RRZ from 100 through 1,000,000 boxes

[Both plotted series](comparison.csv) use the same operator-norm target
of $10^{-3}$. The 78 samples use public capacities and integer resource
sums. Lines connect the samples on logarithmic axes.

At one million, the [finite recursive grid](../qft_lean/README.md) costs
$1.12\times10^{18}$ Toffoli-class gates against RRZ's $6.37\times10^{18}$.
The estimated peak for our chosen storage plan is $1.72\times10^{15}$
logical qubits. RRZ reports 32,489,225. The first sampled gate advantage
occurs at 7,500. The grid uses more qubits throughout the sample.

## Gate counts

[reference.csv](reference.csv) comes from unmodified
`snqft.costs.estimate(n, 1e-3)` in RRZ v1.0.0. Both counts use
`toffoli + and_bloq + cswap + t // 4`. Fixed-angle synthesis is separate.
[gates.csv](gates.csv) includes the entire grid and its descendants,
with the same analytical allowances and arithmetic as the earlier
comparison. The hybrid uses a single split Fourier call and optimized
induction leaves. This finite policy does not establish an asymptotic
scaling law. The [large star counter](../../experiments/qft_qualtran/wide_star.py)
groups identical gate prices. The [clock compiler](../../experiments/qft_qualtran/wide_clock.py)
validates rounded weights using integer arithmetic over the column
heights. We checked the totals with the earlier counters at 100, 1,000,
7,500, 10,000, 100,000 and 1,000,000.

[layouts.csv](layouts.csv) records the earlier winning layout at each
of the original 30 sizes, recomputed and checked against the archive,
and the alternatives tried at new sizes. At extra points below 10,000
the same small search tests four, five and six chunks. Above 10,000 the
[search](../../experiments/qft_qualtran/wide_benchmark.py) screens
5, 6, 7, 8 and 10 chunks through 50,000, then 6, 8, 10, 12 and 14
through 200,000, then even splits from 8 through 20. We first test
fixed bands, then balance the three cheapest splits with particle
block sizes near $0.45,0.50,0.55,0.60$ times the square root of the
chunk width. The final rows minimize full gate cost over tested layouts.

## How to read the qubit panel

Both panels use the gate-selected layout at each size. RRZ supplies
its own logical peak. Our [memory estimate](../../experiments/qft_qualtran/wide_space.py)
combines local Qualtran counts with explicit storage assumptions for
operations that have resource budgets. It retains the shape and ordering
histories through the unsorts, including dense pair comparisons. It adds
the largest of four scratch pools for boundary conversion, positions,
one sweep, or one extraction with a child. Pools are reused across stages
and across repeated calls. The four stage totals in the CSV already
include the resident storage. Their maximum is the plotted estimate.

At one million, about $6.33\times10^{14}$ qubits stay resident. The
peak occurs during boundary conversion, which holds eight sorting
passes through copy-out. The `endpoint_floor` column gives the local
Qualtran count of one such sort, about $1.36\times10^{14}$ at one
million. The earlier 39.3 billion figure at 9,999 referred to one sort.
The total estimate at that size is 381.8 billion. The estimate depends
strongly on retaining intermediates. It is neither a measured global
peak nor a minimum over other circuit implementations. Physical error
correction and factories are outside both counts.

## Reproduce

From the repository root with the [pinned environment](../qft_optimized/induction.md#reproduction-in-an-isolated-environment),
run the following. The final plotting command also works with the saved
CSV and Matplotlib alone.

~~~sh
d=/tmp/fourier-rrz-v1-0-0
export MPLCONFIGDIR="$d/mpl"
"$d/.venv/bin/python" -m experiments.qft_qualtran.wide_reference
"$d/.venv/bin/python" -m experiments.qft_qualtran.wide_benchmark --jobs 4
"$d/.venv/bin/python" -m experiments.qft_qualtran.wide_compare
"$d/.venv/bin/python" -m experiments.qft_qualtran.wide_plot
~~~

The plotter writes `data/plots/qft-wide.png` and `data/plots/qft-wide.pdf`.
