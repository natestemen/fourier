# Repricing the fifth-power Young QFT

At **9,999 boxes**, the fastest tested full recursion still costs
**5.73 times RRZ**. It uses packed log tables and a uniform-rank
particle walk. The new [weight and lookup algorithms](../../docs/qft/hexagon/circuits.tex)
change the alternative that uses multipole series and dyadic partner
boxes. That alternative gets much cheaper, but remains far above
the packed implementation.

The [updated theorem](../../docs/qft/hexagon/main.tex) gives
$O(n^{3/2}D^5)$ gates and $O(nD^5)$ workspace. Comparing the
powers alone at $n=9,999$ and $\epsilon=10^{-3}$ gives $D=26$,
so $D^7/D^5=676$. Unknown constants and the actual choices of
arithmetic matter. Dividing earlier gate counts by 676 would give
a spurious win. The theorem uses a diamond-norm target. For the
finite comparison below we keep the same $10^{-3}$ **operator**
error as RRZ and the [previous sweep](../qft_recursive/README.md).
The finite counts use widths from that schedule, independent of
the illustrative value of $D$.

## Practical comparison

These are analytical Toffoli-class budgets divided by unmodified
[RRZ v1.0.0](https://github.com/joelrajakumar/QFT-for-S_n-resource-estimate/tree/v1.0.0).
A value below one beats the RRZ estimate. The recursive columns require
an internal Fourier grid, recursive skew permutation and gather calls
and recursive block exchanges. Adjacent merges preserve the recursive
index changes. The last column also forces the two exceptional ties
and their virtual sweeps.

| Boxes | Single grid | Full, adjacent merges | Full, mixed ribbons | Both extremes, adjacent merges |
| ---: | ---: | ---: | ---: | ---: |
| 100 | 89.76 | 254.82 | 268.91 | 447.17 |
| 1,000 | 11.64 | 35.10 | 38.68 | 53.45 |
| 5,000 | 3.79 | 9.24 | 10.78 | 14.25 |
| 8,192 | 2.49 | 5.89 | 7.08 | 10.55 |
| 9,999 | 2.47 | 5.73 | 6.78 | 10.32 |
| 10,000 | 2.47 | 5.73 | 6.78 | 10.32 |
| 100,000 | 0.769 | 1.556 | 1.902 | 3.012 |
| 1,000,000 | 0.372 | 0.608 | 0.757 | 1.205 |

Through 10,000 the packed columns reproduce the archived policy
search and the upstream RRZ numbers. No win occurred at the 15 sampled
sizes strictly below 10,000. At 9,999 the best full estimate is
156.65 trillion class gates versus 27.33 trillion for RRZ.

The last two rows use **fixed follow-up policies**. Take the prior
[retained grid](../qft_optimized/grid.csv) chunk counts of six and
ten, a two-way inner split and the previous cutoff rule. The block
width is four except in the last column where both extremes must
be present. The single grid also uses the newer boundary and transfer
allowances. RRZ denominators at these sizes come from the
[original unrounded rows](../qft_optimized/base.csv). These two
observations do not identify the first winning size. Neither the
small splits nor the finite packed kernels are claimed to realize the
theorem's asymptotics when continued indefinitely.

### Could the new moments replace the packed tables?

At the six-way 9,999 root the finite backend constructs a star table
for **21,860,107** class gates per tick. At the same coordinate width
and 49 output bits, the new moment budget alone is **887,922,927,360**
per tick. This test waives all extra precision, conversion to base two,
exponentiation and particle work for the series method. Its remaining
budget is still 40,618 times the packed table price.

The [screen](packed.csv) also checks a more favorable artificial price.
Every outer split $m\ge2$ in this packed clock reserves at least $nm$
ticks. Its log precision is at least 16 bits. Even $2n$ moment tables
at order 16 exceed the whole RRZ count at every sampled size below
10,000. This is a floor on the specified budget formulas for a direct
table substitution. It says nothing about the minimum gate cost of
computing the weights by other methods.

## What changed in the series construction

The new schedule sorts **before** generating moments, divides by the
short word $ic$ in the descending Horner recurrence and batches particle
requests at an absolute prefix depth. One variable-depth join still
supplies the two descriptor totals per launch. On the fixed four-way
root at 9,999, the model's box calculation falls from
$1.45\times10^{19}$ to $1.18\times10^{13}$ class gates per cell.
Lookup work falls from $3.18\times10^{13}$ to $6.63\times10^{12}$.
The original box allowance used very wide common-denominator operands,
so that factor is highly sensitive to the implementation model.

The cost of exponentiating the final logarithm determines how much
these improvements affect the total. To isolate it, the sweep uses
**the same exponential implementation on both sides** of each pair.
For the full recursion with adjacent merges, the paired comparison
at 9,999 uses five top-level chunks, two inner chunks and a four-way
exchange split. All four rows have the same call graph.

| Series schedule | Exponential pricing | Class gates | Relative to RRZ |
| --- | --- | ---: | ---: |
| Previous | Original wide arithmetic | 5.551e26 | 2.031e13 |
| Fifth power | Original wide arithmetic | 5.270e26 | 1.929e13 |
| Previous | Short multiplications | 2.805e25 | 1.026e12 |
| Fifth power | Short multiplications | 5.609e21 | 2.052e8 |

With the historical exponential price the new schedule saves **5.05%**.
When both use the tighter price it reduces the total by a factor of
**5,001**. Even this result is about **205 million times RRZ**.
The tighter price is a separate engineering change. It uses the
same exact Taylor numerator as before. The old four-way split
policy labelled `deep_fixed` is also retained for comparison with
the archived `series` row. On that tree the historical count is
$1.736\times10^{30}$, the new count at unchanged exponential pricing
is $1.669\times10^{30}$, and the tighter new count is
$1.810\times10^{25}$.

### Reading the files

* [comparison.csv](comparison.csv) has the optimum in each tested
  family for five implementations. `paired_old_exp` and
  `paired_short_exp` divide previous by revised class counts on
  the **same** tree, selected using `d5_short`. `exp_change` isolates
  the change in exponential pricing. `atan_change` substitutes the
  paper's arctangent arithmetic on that tree. Packed fields are
  populated only for the original sweep.
* [detail.csv](detail.csv) contains all 890 family winners, including
  split choices, call counts, class breakdown, T and two-qubit
  estimates. There are 18 input sizes, ten families through 10,000
  and nine at the two larger sizes. `deep_fixed` includes the
  earlier series sensitivity, so it is counted just once per backend.
* [cells.csv](cells.csv) separates weights, reads, rotations and
  exponentiation for a root cell of `deep_fixed`. `packed_local`
  is a standalone full-capacity local reference. The actual packed
  clock and table prices appear in [packed.csv](packed.csv).
  [large.csv](large.csv) records the eight additional packed policies.
* [Arithmetic and assumptions](model.md) gives the operation and
  error budgets, synthesis convention and limitations.

## Reproduction

Run from the project root. The full comparison reads the checked-in
reference rows and reoptimizes the series schedules. The second command
independently regenerates the packed controls used through 10,000.

~~~sh
uv run python -m experiments.qft_d5_compare
uv run python -m experiments.qft_recursive_sweep --output-dir /tmp/qft-packed-check
uv run python -m experiments.qft_d5_compare 9999 --output-dir /tmp/qft-d5-check
uv run python -m pytest -q tests/test_qft_d5.py tests/test_qft_d5_data.py
~~~

To refresh the RRZ denominators use the [pinned upstream environment](../qft_recursive/README.md#search-and-reproduction).
The [benchmark](../../experiments/qft_d5_compare.py) uses only
logical gate estimates. A full recursive qubit peak and an emitted
end-to-end gate list remain open.
