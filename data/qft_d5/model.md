# Implementation and limits of the fifth-power comparison

The source is the [revised circuit proof](../../docs/qft/hexagon/circuits.tex)
at `357011e`. The [call graph](../../experiments/qft_recursive_plan.py),
[error allocation](../qft_recursive/model.md) and reference denominators
are unchanged. All comparisons here are finite engineering budgets
on the earlier Clifford+T cost convention. The proof gives order
bounds with unspecified constants. It does not predict a numerical
improvement factor at a particular size.

## Paired experiments

The [benchmark](../../experiments/qft_d5_compare.py) optimizes the
same [policies](../../experiments/qft_recursive_sweep.py) separately
for each of the following. The packed control is a separate circuit.

| Name | Logarithms and reads | Exponential | Angle arithmetic |
| --- | --- | --- | --- |
| `series` | Archived | Full-width allowance | CORDIC |
| `d5` | Revised | Full-width allowance | CORDIC |
| `series_short` | Archived | Short factor | CORDIC |
| `d5_short` | Revised | Short factor | CORDIC |
| `d5_atan` | Revised | Short factor | Horner arctangent |

The old [series estimator](../../experiments/qft_recursive_kernels.py)
did not literally implement every seventh-power operation. In particular,
it already priced a shared phase gradient and CORDIC. Both primary
contrasts retain that finite implementation. `d5_atan` replaces
computed angles in cells, signed deletions and Young generators.
Uniform digit angles remain public. We still use the certified gradient
for rotation synthesis. The manuscript's Kuperberg bound specifies no
concrete word lengths for these instances. This comparison assigns
no fictitious savings to changing a synthesis theorem. It does not
claim to have synthesized Kuperberg words.

All local charges go through the [recursive aggregator](../../experiments/qft_recursive_cost.py),
including internal Fourier grids, ordinary ribbon crossings, both
active subproblems, virtual cells, deletions and leaf actions.
Unchanged routing and conversion charges remain. The table optimizes
each backend independently and also re-evaluates all five at the
`d5_short` winner in each family. An archived `series` count exists
for `deep_fixed` at every original size and must match exactly.

## Weight computation

[The integer reference](../../experiments/qft_d5_weights.py) implements
the sorted scan and signed floor recurrence. Use the original
[precision plan](../../experiments/exterior_resources.py) including
the moment order $p$, mass width $B$ and angle bits $b$. Charge four
offsets at each of $d-1$ possible nontrivial widths. At width $2^\ell$
the signed source shift fits $\ell+2$ bits and the centered target
fits $\ell+4$ bits. Each of the $2K$ possible coordinates can
supply a source and a request. Sort $4K$ records of
$4d+2\operatorname{bitlength}(2K)+12$ bits once per offset and
width, breaking ties by source first. Empty boxes give zero and the
parent check selects each distance of at least two exactly once.

Let $f=\operatorname{bitlength}(2K)$ and $g=\operatorname{bitlength}(p)$.
Use $U_i=i\ell+f+4$ for moment $i$ and $V_i=U_i+p+g+6$ for the
numerator of the signed short division. The bound
$|M_i|\le2K(2^\ell)^i$ and contraction by $1/|c|$ leave headroom
for the next term and factor $i$. Shift the moment by $p$ and
compute the integer quotient of
$(2^p M_i+i h_{i+1})/(ic)$ downwards. The divisor fits
$\ell+4+g+1$ bits. The [cost code](../../experiments/qft_d5_cost.py)
uses $12wr$ for a product or division of widths $w,r$. Its
closed sums over $U_i,V_i$ count the powers, segmented prefix
scans, numerator updates and divisions without creating a Python
object for every bit. It budgets both roles on all sorted slots.
The join includes reversal. Arithmetic is reversed before switch
erasure, and the table is erased after its last use.

For the logarithm scale into $[1,2)$ and use $p$ Horner terms of
$2\operatorname{atanh}(u)$, $0\le u\le1/3$. Each step loses less
than two units of $2^{-p}$ including the public coefficient floor.
The multiplier is at most $1/9$, the final factor is at most $1/3$
and the last floor costs less than one unit. The series tail
and rounding together fit four units. The same bound applies to
$\log 2$. Truncating the moment recurrence costs less than two
units by the $1/3$ contraction. Its omitted tail costs at most
one unit per source. Allowing for scaling, charge signs and offsets,
the absolute log error fits

$$
 \Delta=4d(2K)(4d+24)2^{-p}.
$$

The counter checks $\Delta<1/4$ and
$2^{2d+1}\Delta+2^{-p}<2^{-B-2}$ for each width. Here the
exponential derivative bound follows from interlacing. We retain
the [original exponential tail bound](../../docs/qft/compiler/exterior-resources.md).
Including nearest rounding, each positive squared weight is within
one mass unit. Tests check both interlacing orders, including direct
rational products and an independent high-precision sum of logarithms.

## Why the exponential matters

Both prices evaluate the same $m=16p$ terms by the
[exact numerator recurrence](../../experiments/exterior_resources.py).
The old estimate allows eight full-width arithmetic operations per
term at width $32p(p+\operatorname{bitlength}(16p)+4)$. This loose
allowance dominates the original budget.

Each numerator update actually multiplies the running integer by
the signed fixed-point log word, then adds a shifted public
factorial coefficient. Since $|z|\le p$, that factor fits
$p+\operatorname{bitlength}(p)+2$ bits. Reserve

$$
 W=m(p+\operatorname{bitlength}(m)+2)+\operatorname{bitlength}(m)+4
$$

for the accumulator. This covers the factorial, the shifted products
and the sum of $m$ terms. Charge $m-1$ short products plus $4W$
per addition. The denominator is public. Interlacing bounds the
final quotient by $2^{B+2d}+1$, so allow $B+2d+2$ shifted
denominator trials on $W$ bits, plus rounding. Include $2K$ nodes
and cleanup in both prices. This tightening changes neither precision
nor the mathematical output. Consequently `series_short` and
`d5_short` are a useful comparison even though the earlier archived
price did not exploit it.

## Particle launches and rotations

At each absolute depth a slot with prescribed prefix length $q$
writes a known bit up to $q$, then requests both children of the
preceding prefix from that depth's table. The target bit is absent
from the address. [Tests](../../tests/test_qft_d5.py) include
repeated requests, empty prefixes and arbitrary current target bits.

For width $w$ as in the previous series read budget, let $J(s)$
be its bitonic join price on $s$ records. Build the two banks at
$2(d+1)J(2K)$. The lookup allowance per launch is

$$
 8\left[J(2K(d+1)+2K)+dJ(3K)+J(2K)\right].
$$

These terms cover the two variable-depth box totals, one public
depth bank with two requests per particle, and membership. Keep
the previous $4t+2$ launch count and $d+2$ layers of angular and
control work, including the flag. Deletions skip the particle
lookup network. The arctangent sensitivity uses $b+8$ fractional
bits, the integer ratio and square root, the reduction to
$|u|\le1/2$, and one rational product and division per term.
The reference checks endpoints, the complementary branch and
selected exact angles beyond binary64 precision.

All T and two-qubit budgets have the same assumptions as the
[recursive model](../qft_recursive/model.md). We did not replace
the earlier finite gate conventions with an unknown big-O constant.
In particular, the size of the needed reversible history, simultaneous
workspace peak, compilation of the full controlled arithmetic and
tightness of the Boolean allowances remain unverified.
