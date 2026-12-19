# Residue masses by core convolution and sparse tails

18 December 2026. **Finite construction and word reference.** The
[calculator](../../../experiments/fast_log_masses.py) exploits the
area bound of the grid shapes. It computes the same two squared
residue lists and moment prefixes as the
[normalized product circuit](normalized-masses.md). It needs an
additional geometric promise. Interlacing arbitrary $d$-bit nodes
alone does not imply that promise.

At $n=1{,}250{,}000$, $K=1581$, $d=22$ and $b=80$, the proposed
standard Clifford+$T$ ceiling for a star table **including erasure**
is 293,243,697,538 gates, 17.81% of the previous normalized
implementation. The estimated fresh output and scratch requirement
is 10,510,940,962 wires, down from 47,741,666,429. These are
component prices. The implementation checks the integer arithmetic
and counts reversible templates. A complete gate trace has not
been emitted.

## 1. A uniform bound on the number of distant sites

Translate all contents by $n$. Take a public power of two $1\le R\le n$.
The core is the interval $[-R,R)$ before translation. In the
[open cell](open-cell-cost.md#2-read-the-geometry-from-parity)
let the neighbors be $P,S$. Every free finite $y_i=P_i-i$
satisfies
$$
 S_i\ge P_i>S_{i+1}.
$$
Thus row $i$ contains the box at column $P_i$, and this column has
height exactly $i$. The selected rows and columns are distinct. In
particular, this applies to *any subset* of the free $y$ sites.

Suppose $p$ selected sites have $y_i\ge R$ and $q$ have $y_i<-R$.
Among the former, the last selected row has index at least $p$ and
length at least $R+p$. All $p$ corresponding rows are at least
that long. Among the latter, the largest selected column is at
least $q$ and has height at least $R+q+1$. All $q$ corresponding
columns are at least that tall. Their union therefore forces
$$
 n\ge p(R+p)+q(R+q+1)-pq
   \ge R(p+q)+(p+q)^2/4.
$$
Put $c=\lfloor2\sqrt{R^2+n}\rfloor-2R$. There are at most $c$
such $y$ nodes outside the core. Strict interlacing gives at most
$c+2$ finite $x$ nodes outside, one more on each end. Intersect
these capacities with $K-1,K$ respectively.

For a [signed deletion](../induction/local-circuits.md#elementary-signed-run-conversion),
use transposed shapes for V. A changed row $i$ in a horizontal strip
$\mu/\lambda$ has endpoint $x_i=\mu_i-i$, with
$\mu_i>\lambda_i\ge\mu_{i+1}$. The same argument with $P_i=\mu_i$
and $S=\mu$ bounds the $x$ tails by $c$. The square order starts
with $y$ and ends with $x$, so $c+1$ bounds the $y$ tails. This
remains true under legal last-box deletions. Both caps are clipped
to the signed capacity. All uses require the upper shape to have
area at most $n$.

Write $T$ for the sum of the two clipped tail capacities and $N$
for the number of finite slots, $2K-1$ or $2K$. Prepare two
computations on a fixed schedule.

* For **every** original slot compute the mass contribution of
  the core by convolution, using the unit default outside the core.
  Multiply in the contributions of the $T$ packed tails.
* For **every** packed tail slot recompute its entire mass from
  all $N$ original slots, then scatter back. Select this answer
  only for a live tail position.

This uses $2NT$ normalized gap updates. Slots with an inactive
endpoint or a zero gap use one. Every live output sees each
other node exactly once. The redundant first calculation on a
tail position is discarded. It is harmless even if intermediate
defaults there wrap. All arithmetic reverses on every bit string.

## 2. A single integer convolution

Let $F=b+\lceil\log_2 N\rceil+8$. Define $g(0)=0$. For a positive
integer $j$ precompute a public integer $g(j)$ within two units
of $2^F\log_2 j$. Form the core charge sequence $A$ of length
$D=2R$, with $-1$ at active $x$, $+1$ at active $y$ and zero
elsewhere. A site at translated coordinate $t$ has index
$i=t-n+R$. For $0\le v<2D$ let
$$
 B_v=g(|v-D+1|).
$$
Pad $A$ to length $2D$ with zeros, then compute
$AB\bmod(X^{2D}+1)$. Coefficient $i+D-1$ is exactly
$\sum_{j=0}^{D-1} A_j g(|i-j|)$. Folded high coefficients cannot
reach that interval because the product degree is at most $3D-2$.
This is the scaled logarithm of the squared core contribution
at a live $x$ site up to the public logarithm error. Negate it
at a live $y$ site. Self terms vanish.

### An exact transform using only signed permutations as twiddles

For a power-of-two length $L>4$ choose $m=2^{\lfloor(\log_2 L)/2\rfloor}$
and $l=L/m$. Write $Y=X^m$. Split each polynomial into $m$
coefficient vectors of length $l$ by the index modulo $m$.
Use the ring $\mathbb Z[Y]/(Y^l+1)$. Compute the ordinary product
of the two degree-below-$m$ vector polynomials by padding both to
$2m$, taking radix-two transforms with root $Y^{l/m}$, recursively
multiplying corresponding entries by a length-$l$ negacyclic
convolution, and taking the unnormalized inverse transform.
Multiplication by a power of $Y$ is a public signed cyclic shift.
Fold coefficient $j+m$ into coefficient $j$ after multiplying by $Y$.
This restores the relation $X^m=Y$.

The root has half-power $-1$. For any nonzero frequency modulo
$2m$, its geometric sum vanishes by pairing terms a half-period
apart after removing the frequency's power of two. Thus the
transform followed by the inverse multiplies by $2m$. The same
argument works for the pointwise-product identity without any
division. Stop at $L\le4$ and use direct signed convolution there.
If the successive split parameters on a root-to-leaf path are
$m_i$, the full result is multiplied by $2^s$, where
$$
 s=\sum_i\log_2(2m_i),\qquad
 C=2+\sum_i\log_2 m_i.
$$
The first transform stream holds exact signed charges on $C$ bits.
Each level adds at most $m_i$ nonzero inputs per component,
including inside any butterfly. The second stream consists of
classical constants throughout. All products and inverse transforms
can use arithmetic modulo $2^W$ with
$$
 e=\operatorname{bitlength}(4d+4),\qquad W=F+e+s.
$$
Extracting the high $F+e$ bits now gives the exact convolution
modulo $2^{F+e}$. Only its $F$ fractional bits and the integer
part modulo $2^e$ are needed. In particular there is no division
by a nonunit in a residue ring.

## 3. Precision and public constants

For a positive gap $j$, take $a=\lfloor\log_2 j\rfloor$. Compute
$\log_2 j=a+\ln(j/2^a)/\ln2$. For either natural logarithm use
$2\sum_{r=0}^{u-1}z^{2r+1}/(2r+1)$, where $z=(x-1)/(x+1)\le1/3$
for $1\le x\le2$. Take $u=\lceil(F+8)/3\rceil$ and floor each
term on $F+\lceil\log_2 u\rceil+8$ fractional bits. The geometric
tail is below $2^{-3u}$ and the floor error below $2^{-F-8}$.
Both logarithms thus have error at most $2^{-F-7}$. The
denominator stays above $1/2$, so flooring the scaled ratio at the
end meets the two-unit guarantee. The log error after summation
is bounded by $2N2^{-F}\le 2^{-b-7}$.

Let $\eta=2^{-b}$. Split the nonnegative fractional part into
$Q=\lceil F/8\rceil$ bytes, padding the low end with zeros. Use
$$
 P=b+\lceil\log_2\max(K,3Q)\rceil+5
$$
mantissa bits. For byte $j$ starting at one, look up
$2^{u/2^{8j}}$ for byte value $u$. Form these public constants
by starting at one and, for the bits of $u$ from low to high
through $8j$ positions, replacing $z$ by $\sqrt{2^{\mathrm{bit}}z}$.
Use $P+\lceil\log_2(8j)\rceil+1$ fractional bits and integer
square roots with rounding down. Each step loses less than one
unit relatively and an incoming relative loss cannot grow.
The final floor to $P-1$ fractional bits therefore gives relative
loss below $2\cdot 2^{1-P}$ per factor. Multiply these factors,
flooring to $P-1$ fractional bits. Partial products stay in
$[1,2)$ because the exact fractional exponent is below one.

Initialize the numerator mantissa with this product and its
exponent with the convolution's integer part modulo $2^e$.
For the full recomputation on tails start with one instead.
Use [the normalized multiplier and final restoring quotient](normalized-masses.md)
on the remaining factors. There are at most $K$ factors in either
product. The relative loss in numerator and denominator is at
most $(K+3Q)2^{1-P}\le\eta/8$ each. Exponentiating the core log
error changes the exact contribution by at most $\eta/64$
relatively. Consequently the combined ratio has relative error
below $\eta/2$, using
$(1+\eta/64)/(1-\eta/8)$ and $(1-\eta/64)(1-\eta/8)$.
The exact residue bounds $[2^{-2d},2^{2d}]$ keep the final
exponent difference in $[-2d-2,2d+2]$ as before. The final nearest
rounding on $b+2d$ fractional bits contributes at most another
$\eta/2$ relatively. Zeros are exact. The two ordinary moment
prefixes are accumulated at the same widths as for normalized
products. The [launch contract](adjacent-boxes.md#4-a-common-precision-budget)
is unchanged.

## 4. Circuit charges

All figures from the calculator include the full forward tape
and its physical adjoint. The ideal intervening use preserves
the coordinates, count, outputs and arithmetic scratch. The
[relative-phase alternative](direct-clifford-cost.md#one-shared-phase-gradient)
therefore applies to the same tape. Space is a ceiling on fresh
outputs and scratch, with the tape held live. It excludes the
input and users of the table.

The following charges are per **forward** application. In triples
$(X,\mathrm{CX},\mathrm{CCX})$ write $A(w)=(0,8w,w)$ and
$S(w)=(w+1,9w,w)$ for fresh addition and subtraction, and
$V=(0,3,1)$ for a one-bit selector. These are the
[normalized templates](../../../experiments/normalized_masses.py).
The [merge counts](../../../experiments/shared_lookup_cost.py)
include literal comparator and swap circuits.

* **Transform.** At a level with $U$ coefficients summed over its
  recursive calls, each direction has $U\log_2(2m)$ butterflies.
  A signed twiddle merely interchanges sum and difference on
  the affected outputs. Charge $A(C)+S(C)$ forward and
  $A(W)+S(W)$ inverse per butterfly, then $US(W)$ for the fold.
  The next level has $2U$ coefficients. Two outputs use at most
  $5w+2$ fresh bits at width $w$. Reserve another $2UC$ fresh
  bits per level for padded input. The public kernel transform
  is precomputed.
* **Leaves.** Split a signed $C$-bit charge into windows of at most
  four bits, including its negative high coefficient. Each output
  in a leaf is a sum of public multiples of these windows modulo
  $2^W$. For a window of $z$ bits generate its unary decode by
  splitting live indicators with one AND and one XOR per split,
  costing $(1,2^z-1,2^z-1)$ and $2^z$ wires. Reuse it across
  the leaf. Each selected constant output bit costs at most one
  $X$ and $2^{z-1}$ CNOTs by complementing the truth table if
  more than half its entries are set. For leaf length $l_0$ put
  $v=l_0\lceil C/4\rceil$. Charge $v$ selected words and
  $(v-1)A(W)$ per output. This needs $vW+(v-1)(2W+1)$ wires.
* **Routing.** Merge the alternating slots, padded to the next
  power of two $a$, with the $2R$ public grid sites. The key
  consists of an inactive flag, $d$ coordinate bits and a kind
  bit, source first. Zero inactive coordinates for sorting.
  A live source followed immediately by an equal grid site marks
  exactly one match. One comparison suffices for equality since
  the keys are ordered. Use the species bit to write its signed
  two-bit charge on the grid side. Route charges by reversing
  recorded switches on their payload alone. Sign extend, transform,
  copy the $F+e$ high result bits, route them forward, conditionally
  XOR the matching payload onto its adjacent source and route back.
  For each merge switch charge comparison on $d+2$ bits and
  controlled swaps of widths $d+3$, $2$ and twice $F+e$.
  Retain the carry bits, $d+2$ per switch. Outside the switches
  the counter allows four comparisons per input slot for live,
  low, high and masking, one per merged record for adjacency,
  copies of keys and answers, sign extension and a subtraction
  per source for the opposite potential. The loose space reserve
  per merged record is $32d+10(F+e)+2C+100$ bits.
* **Tail packing.** Sort each list separately on one tail flag,
  padding to the next power of two at least $K$. For each bitonic
  comparator use $(2,0,1)$ to determine the exchange, save one
  bit, swap $d+1$ record bits and later route the mass back by
  the recorded swap. Select the appropriate result by $V$ per
  mass bit. Each row has room for the copied record and two
  mass words in addition to its arithmetic history.
* **Exponentials, gaps and output.** Use the same unary-decoded
  constant method for each eight-bit factor and $Q-1$ full
  $P$-bit products, dropping unused low bits by wiring. Each
  of $2NT$ updates first uses two subtractions and a selector
  for the absolute gap, an OR chain to detect zero, and a mask
  to one. This fits $2S(d)+(2,6d+4,3d+5)$ gates and $10d+16$
  fresh bits. Each then uses the normalized update at width $P$.
  Count $N+T$ final quotients, exponent copies and starts, then
  $N$ coordinate products and pairs of prefix additions. These
  use the same wire and gate formulas as the normalized circuit.

For the example above $R=16{,}384$, $T=78+76$, $F=100$, $P=96$,
$C=16$, $s=17$, $W=124$. The standard charges including reversal
are as follows.

| Component | Clifford+$T$ gates |
| --- | ---: |
| Core convolution | 94,750,507,008 |
| Routing | 3,457,925,744 |
| Fractional exponentials | 25,678,225,450 |
| Gap updates involving the tails | 163,541,365,064 |
| Final quotients and prefixes | 5,815,674,272 |

## 5. Range and verification

The transform has $O(R\log R)$ scalar leaf entries. Indeed each
split doubles the total coefficient count and replaces its local
log-length $u$ by $\lceil u/2\rceil$, down to $u\le2$.
The accumulated number of butterflies is
$O(R\log R\log\log(4R))$. All remaining work fits
$\widetilde O(R+K+KT)$ when coordinate width and precision are
polylogarithmic. Since $T\le 2n/R+2$, the grid choice
$K=\Theta(\sqrt n)$ permits $R$ of order $\sqrt{Kn}$, yielding
$\widetilde O(K^{3/2})$ gates for this table. This improves the
quadratic finite product but is asymptotically slower than the
[near-linear multipole construction](exterior-mass-compiler.md).
Small signed strips may still favor the normalized product.
The calculator minimizes gate cost over the public dyadic radii,
without examining any quantum data.

Run the following from the repository root.

~~~sh
python -m experiments.fast_log_masses
python -m pytest -q tests/test_fast_log_masses.py
~~~

The [tests](../../../tests/test_fast_log_masses.py) compare scaled
negacyclic transforms with direct convolution in several word rings,
check public constants, enumerate interlacing shape pairs through
area 13, and compare padded mixed-core and tail results against
exact rational products through $b=80$. These tests cover the
word evaluator. Arithmetic, routing and scratch prices remain
analytical upper bounds.

A full-width word test at the displayed parameters takes a staircase
of 1,500 rows, adds 62,125 boxes to its first row and appends
62,125 rows of length one. Its area is 1,250,000. Set both
neighbor shapes equal to this partition. Its 1,501 addable and
1,500 removable contents include both positive and negative tails.
Comparing all outputs to exact integer gap products gives maximum
relative error about $4.25\times10^{-28}$, under one thousandth of
the allowed $2^{-80}$. This checks one large instance of the
read-only arithmetic, before any particle rotations.
