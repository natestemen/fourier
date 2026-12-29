# Full symmetric-group QFT recursion below 10,000 boxes

The [fifth-power follow-up](../qft_d5/README.md) reprices the revised
weight and lookup circuits, reproduces these packed estimates and adds
two larger recursive comparisons. This page preserves the earlier sweep.

**No tested recursive schedule beats RRZ.** At $n=9,999$ the cheapest
schedule with both a nested Fourier grid and recursive permutation,
gather and block-exchange calls costs **5.73 times RRZ**. Keeping
the mixed ribbon circuit in those exchanges costs **6.78 times RRZ**.
The minimum was at 9,999 among the 15 sampled sizes below 10,000.
We include 10,000 separately for continuity with earlier benchmarks.

The main obstacle is the cost of a grid. Even granting every smaller
Fourier transform and every permutation action for free, the cheapest
packed outer grid at 9,999 costs **40.60 trillion** Toffoli-class gates.
RRZ's entire estimate is **27.33 trillion**. Under this pricing model
the outer cost alone must fall by at least 32.7% before a win is
possible. Improvements to the induction leaves alone cannot do it.

## Results

Entries are multiples of the unmodified RRZ v1 estimate at $10^{-3}$
operator-norm error. Smaller is better. The first column of ratios
is an optimistic diagnostic. The other columns include the work of
all their calls. Read the [whole sweep](comparison.csv), the
[per-family budgets](detail.csv), the [outer-grid breakdown](outer.csv)
and the [reference rows](rrz.csv).

| $n$ | Outer only | Single grid | Nested F | Full, adjacent merges | Full, ribbons | Both extremes, adjacent merges | Both extremes, ribbons |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 82.87 | 89.76 | 253.29 | 254.82 | 268.91 | 447.17 | 667.96 |
| 1,000 | 9.25 | 11.64 | 34.83 | 35.10 | 38.68 | 53.45 | 140.18 |
| 5,000 | 2.55 | 3.79 | 9.14 | 9.24 | 10.78 | 14.25 | 74.03 |
| 8,191 | 1.52 | 2.56 | 6.05 | 6.12 | 7.24 | 10.43 | 58.41 |
| 8,192 | 1.51 | 2.49 | 5.82 | 5.89 | 7.08 | 10.55 | 64.20 |
| 8,500 | 1.78 | 2.84 | 6.56 | 6.63 | 7.80 | 11.35 | 62.76 |
| 9,999 | 1.49 | 2.47 | 5.67 | 5.73 | 6.78 | 10.32 | 56.35 |
| 10,000 | 1.49 | 2.47 | 5.67 | 5.73 | 6.78 | 10.32 | 56.35 |

The best complete **single** grid at 9,999 uses three chunks and
costs 67.50 trillion gates. The [previous pricing](../qft_optimized/grid.md)
at the same width and chunk count gives 92.30 trillion. The reduction
comes mainly from repricing boundary sorts, strip scans, the clock
directory and supported-action wiring. It depends on the new Boolean
construction allowances. The standalone fast induction algorithm from
the earlier comparison is excluded from the search.

### Where the full schedule spends its time

For `full_ladder` at $n=9,999$, take six chunks at the root,
two in each nested grid and a Fourier base cutoff of 1,666.
The $8\times6=48$ full-width calls of size 1,667 each open another
grid. The two output unsorts call four gathers, which lead to four
exchanges of 5,000 boxes. Each exchange uses blocks of width four.
At these widths there are no extreme ties. The actions inside the
extractions and the nested grids stop below the permutation cutoff.
There are 24,056 induction leaves. Repeated subproblems pay the full
price even where they share a classical cost calculation.

| Component | Trillion Toffoli-class gates |
| --- | ---: |
| Outer grid | 73.47 |
| 48 internal grids | 58.25 |
| Induction leaves | 22.19 |
| Young generators, including adjacent merges | 1.00 |
| Permutation controls and padding | 0.67 |
| Merge controls and interval addressing | 0.43 |
| Index transfers and digit launches | 0.64 |
| **Total** | **156.65** |

The outer and internal grids account for 84% of that estimate.
The full schedule with ribbon kernels and the same splits costs
185.24 trillion. Forcing the exceptional low and high groups to
execute gives another comparison. The cheapest adjacent variant uses
a split of 39 at width 5,000 and performs 104,960 virtual cell calls.
The virtual work alone costs 119.27 trillion. It is included in the
281.99 trillion total. A small split repeated deeply performs much
worse. For example `deep_fixed` makes 110,850,596 nonterminal
exchanges and 2,430,097 nonterminal Fourier calls.

### Scope and interpretation

The [paper's sufficient split](../../docs/qft/hexagon/bounds.tex) is
$2^{70}$. It would take a direct base case throughout this range.
The experiment uses smaller splits and exact finite invocation
multiplicities to investigate when recursion starts paying for itself.
The $\widetilde O(n^{3/2})$ proof does **not** imply that repeating
these small splits with finite, sometimes quadratic kernels has that
growth rate. A compiler can use these policies below a fixed threshold
and revert to the asymptotic schedule above it.

Counts are logical circuit **estimates**. The [model note](model.md)
separates call counts, arithmetic budgets, layer cutoffs and construction
allowances. We use [RRZ v1.0.0](https://github.com/joelrajakumar/QFT-for-S_n-resource-estimate/tree/v1.0.0)
on their own registers without surcharges. We charge one-line input
and two row words plus a partition on our side. As in the
[prior comparison](../qft_optimized/README.md), fixed rotations
are outside the class metric. Our T and two-qubit estimates include
one synthesized gradient and its reversal. At 9,999 the `full_ladder`
estimates are $1.27\times10^{15}$ T and $4.97\times10^{15}$ two-qubit
gates. The retained star and walk alone at the two-chunk outer minimum
budget 46,519,720 logical qubits. RRZ's reported peak is 303,715.
`outer.csv` lists named workspace components only. A peak for the
complete recursive circuit still needs a lifetime and history-tape
analysis. No end-to-end gate trace or independently certified resource
bound is claimed.

## Search and reproduction

[The sweep](../../experiments/qft_recursive_sweep.py) evaluated 15,530
family trials below 10,000, including repeated controls. Top-level
chunk counts were 2 through 10, 12 and 16. Internal splits were 2, 3,
4 and 6. A nested policy forces the largest chunk to recurse. The
search uses a common cutoff for all Fourier calls in a policy.
It tries exchange splits 2, 4, 16 and splits targeting block widths
32, 8 and 4. For the literal extreme tests it tries 2, 4, 8 and
the largest split retaining a high key. It also probes deeper fixed
policies. The search is discrete. Only the outer-only calculation
covers every possible chunk count at each sampled size.

| CSV family | Required work |
| --- | --- |
| `single` | One grid, direct actions and induction leaves |
| `gather` | One grid with recursive permutations and gathers, direct exchanges |
| `exchange` | One grid with recursive block exchanges |
| `nested` | Two or more grids along a path, direct or gathered actions |
| `full`, `full_ladder` | Nested grids and all four call types split, with ribbon or adjacent ordinary merges |
| `virtual`, `virtual_ladder` | Same, forcing both exceptional ties at each split exchange |
| `deeper` | Best of three policies with small direct cutoffs |
| `deep_fixed`, `series` | Same four-way recursive tree, using finite tables or the expensive moment-series construction |

To regenerate all rows from the checked-in RRZ references, run
the following from the repository root.

~~~sh
uv run python -m experiments.qft_recursive_sweep
uv run python -m experiments.qft_recursive_sweep 9999 --output-dir /tmp/qft-9999
uv run python -m pytest -q tests/test_qft_recursive_plan.py tests/test_qft_recursive_cost.py tests/test_qft_recursive_data.py
~~~

To refresh the RRZ reference rows, run
`python experiments/qft_recursive_rrz.py > data/qft_recursive/rrz.csv`
with the interpreter in the pinned upstream environment
(`snqft-resources==1.0.0` and `qualtran==0.7.0`). The local sweep
itself needs no external RRZ checkout.

To inspect another split, run the following in the project environment.

~~~python
from experiments.qft_recursive_plan import Policy
from experiments.qft_recursive_cost import price

p = Policy(f_split=6, b_split=1250, f_base=1666, p_base=5000,
           g_base=5001, b_base=1, inner_split=2, plain_factor=2,
           adjacent_merges=True)
print(price(9999, p))
~~~
