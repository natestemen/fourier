# A common coin for the finite star transform

19 December 2026. The [particle launch](../../../experiments/local_particle.py)
replaces the [adjacent walk](adjacent-boxes.md) in a finite
[open cell](open-cell-cost.md). Both directions use the **same**
integer coin interval length for a pair. The lengths can have constant
relative error. One comparison on the column side then determines
the overlap to full precision. This is a variant of the
[row and column overlap construction](../../../experiments/coherent_overlap_encoding.py)
with comparator-based sampling.

At capacity $K=141$, coordinate width $d=15$ and $b=64$ fractional
bits, the proposed cost is 232,280,012 elementary Clifford+$T$ gates
per particle, plus 1,157,328 setup gates shared by a block. The
particle walk uses 12 amplification rounds, 76 coin bits and no
computed probability rotations. Its inputs include a separate
table of binary logarithms of squared residues. The table, geometry,
wedge conversions and surrounding routing have separate prices.
There is a literal gate emitter for both launches. The complete
cost includes analytical allowances. This is a finite option with
$O(K^{3/2})$ work per particle at fixed word widths.

## 1. Integer intervals

Take the [strict interlacing star](exterior-resources.md#1-interface-and-bounds)
of size $k\le K\le2^d$, with the last column representing the star.
Write $D_{ij}=|x_i-y_j|$ for a finite pair. At the star take
$D=1$ and $\beta=1$. The matrix has magnitude
$|A_{ij}|=\alpha_i\beta_j/D_{ij}$ with signed finite gaps.
By orthogonality, the absolute sum on **every row and every column**
is at most $\sqrt K$.

Put $t=\lceil\sqrt K\rceil$, $\lambda=\sin(\pi/(4t+2))$,
$r=\lceil\log_2K\rceil$, $h=r+5$, $m=b+r+4$ and $\eta=2^{-b}$
with $b\ge16$. Input log words give $\log_2\alpha_i^2$ and
$\log_2\beta_j^2$ to absolute accuracy $\eta$. Denote their integers
scaled by $2^b$ by $a_i,c_j$. Define
$$
 X_i=16a_i+L,\qquad Y_j=16c_j,\qquad
 \ell_{ij}=(X_i+Y_j)2^{-b-5},
$$
where $L$ encodes $\log_2\lambda^2$ to error $\eta/4$ with
$b+4$ fractional bits. Thus
$|\ell_{ij}-\log_2(\lambda\alpha_i\beta_j)|\le9\eta/8$.

The [public sine calculation](../../../experiments/exterior_compiler.py)
with one descriptor and $f=b+2\operatorname{bitlength}(2t+1)+6$
fractional bits gives an integer $U$ within one of $2^f\lambda^2$.
Indeed the Machin and sine series are computed as rationals with
at least 24 guard bits and rounded at the end. Since
$\lambda\ge1/(2t+1)$, the relative error is below $\eta/64$.
Evaluate the [public integer logarithm](fast-log-masses.md#3-precision-and-public-constants)
at $U$ with $b+4$ fractional bits, then subtract $f$ in that
scale. Its two-unit bound and the sine error fit $\eta/4$.

For each positive gap let $g=\lfloor\log_2D\rfloor$ and
$v=\lfloor16D/2^g\rfloor$. Compute
$$
 G=16g+\lfloor16\log_2(v/16)\rfloor,\qquad
 a=\lfloor X_i/2^{b+1}\rfloor+\lfloor Y_j/2^{b+1}\rfloor+2-G.
$$
Only the leading bit and four more bits of $D$ enter $G$.
The integer $a$ satisfies
$$
 2^{\ell_{ij}}/D \le 2^{a/16}
 \le (17/16)\,2^{3/16}\,2^{\ell_{ij}}/D.
$$
Here $17/16$ covers replacing $D$ by its leading five bits.
The other factors bound one gap log rounding and two upward
log-weight roundings. Use coarse interval length
$$
 N_{ij}=1+\lfloor 2^{h+a/16}\rfloor .
$$
On either axis
$$
 2^{-h}\sum N_{ij}
 \le K2^{-h}+(17/16)\,2^{3/16+9\eta/8}\lambda\sqrt K
 \le 1/32+(17/16)(8/7)(11/14)<1.
$$
For the penultimate inequality use $3/16+9\eta/8<19/100$ and
$2^{19}7^{100}<8^{100}$. This proves $a<0$ and shows that
all cumulative endpoints fit $h$ bits. Disabled slots use zero.

## 2. Launches without a rank rotation

For a source on either side, scan the opposite list in rank order.
Build its $K$ cumulative endpoints including inactive repetitions.
Start with $m$ controlled Hadamards, giving the uniform integer coin
$z$ in $[0,2^m)$. Compare its high $h$ bits to the endpoints, write
the rank containing the coin into a fresh register by XOR, and mark
a side-private miss if beyond the terminal endpoint. Undo these
tests before changing the coin. Select the preceding endpoint from
the new rank and subtract it modulo $2^h$ from the high bits.
Reverse this last selection using the unchanged rank. A successful
pair now has a residual coin in $[0,N_{ij}2^{m-h})$. Erase the scan
and source lookup by their adjoints.

For the column launch only, use the two ranks to apply the finite
gap sign and test a rejection bit. Split
$\ell_{ij}=w+u$ with $0\le u<1$. Set $Q=\lceil(b+5)/8\rceil$ and
$P=b+\lceil\log_2(3Q)\rceil+4$. The [byte exponentiation procedure](fast-log-masses.md#3-precision-and-public-constants)
gives $W$ such that $W/2^{P-1}$ approximates $2^u$ from below
with relative error at most $3Q2^{1-P}\le\eta/8$.
On residual coin $z'$ accept exactly when
$$
 (z'+1)D\,2^{P-1}\le\lfloor W\,2^{m+d}/2^{d-w}\rfloor.
$$
The shift is nonnegative since $\lambda\le1/2$, $|A_{ij}|\le1$
and $D\le 2^d$. This accepts the first
$M_{ij}=\lfloor W\,2^{m+w+1-P}/D\rfloor$ offsets.
The upper envelope proves these fit in the common interval.

Only a valid pair with an accepted residual coin has support in
both launches. Miss bits are private and raw invalid source ranks
always miss, preserving the source. The two valid-invalid cross
blocks are exactly zero. Hence the signed overlap $B=L^\dagger R$
on active ranks is $\operatorname{sign}(A_{ij})M_{ij}/2^m$.
It satisfies
$$
 |B_{ij}-\lambda A_{ij}|
 \le 2\eta\lambda |A_{ij}| + 2^{-m},\qquad
 \delta=\|B-\lambda A\|\le
 2\eta\lambda\sqrt K + K2^{-m}<2\eta.
$$
The entrywise estimate uses the $9\eta/8$ log error and $\eta/8$
relative loss. The operator estimate uses the largest row and column
absolute sums. All predicates are reversible computations, restored
before leaving the launch regardless of the initial signal values.
In particular no endpoint comparison history survives a change to
the coin. A disabled particle has zero lengths, a disabled miss write,
no Hadamards, a masked comparison and no sign.

## 3. Error of the amplified circuit

Take an SVD $B=U\Sigma V^\dagger$. The [two-reflection argument](exterior-resources.md#4-coherent-one-particle-walk)
applied to corresponding singular vectors uses angle
$\arcsin\sigma_i$. Each $\sigma_i$ differs from $\lambda$ by
at most $\delta$. Both are below $1/2+2\eta$, so their angle
difference is at most $2\delta$. After $t$ rounds and undoing
the row launch, the norm distance to the clean polar map
$UV^\dagger$ is at most $2(2t+1)\delta$, **including leakage**.
This follows from the chord length on each two-dimensional plane
and orthogonality of the planes. Moreover
$$
 \|\lambda UV^\dagger-\lambda A\|
 \le\|\lambda I-\Sigma\|+\delta\le2\delta .
$$
Thus the total error per active particle is at most
$4(2t+1)\delta\le40t\eta$. No precision is needed for a deliberately
coarse interval aside from its containment guarantee. Summing over
the occupied slots and adding the [two wedges](open-cell-cost.md#5-wedge-price-and-precision)
gives the coefficient
$K(40t+3\operatorname{bitlength}(K))$ multiplying $2^{-b}$.
The same bound holds for the adjoint on the ideal image. Inactive
slots also disable the signed reflections and final rank swap.

## 4. Gate charges and checks

Use the standard 15-gate exact Toffoli throughout the walk. No
relative-phase discount is assumed here. Write
$e=\operatorname{bitlength}(4d+4)+3$, $u=b+4+e$,
$a_0=\max(1,r)$, and $s=e+4$. The signed integer ranges fit by
$|\log_2\alpha^2|,|\log_2\beta^2|\le2d$ and
$|\log_2\lambda|\le\log_2(2t+1)$. Prepare fixed-length records of
coordinate, shifted log, live bit and star flag. The input star
column is inserted at rank $k-1$ by setting its log to zero.
Allow per pair of slots $24u$ gates for the shifted addition and
$u$ for the public word, $4\cdot24(a_0+1)$ for live and star
tests and $15u+120$ for star masking and copies. Pad by zero wires
for the unsigned coordinate at the final possible star. Double
this setup for erasure.

The [counter and emitter](../../../experiments/local_particle.py)
use the following charges. Addition uses at most $24w$ gates on $w$
bits with a fresh carry result, subtraction $25w+1$, a selector
$18w$, and a unary decoder fewer than $18\cdot2^w$. Public values
need only CNOTs controlled by the decoder bits. A quantum lookup
costs an additional 15 gates per output bit per table slot.
The counter always includes the full adjoint of each scratch tape.

* Per target the absolute gap takes two subtractions and two
  selectors, including the star case. Flag the leading one by a
  high-to-low scan, copy the four following bits into a clean word
  under those flags and use a 16-entry table for the low digits
  of $G$. Charge $d(24+60+\operatorname{bitlength}(d))+16\cdot22$.
* Use three $s$-bit additions or subtractions for $a$ and a 16-entry
  public table for $\lfloor 2^{h+(a\bmod16)/16}\rfloor$.
  Drop one bit and shift right by the complement of the signed
  high part of $a$. This needs $e$ controlled shifts of $h$ bits.
  Mask to zero and add into the cumulative count with the live bit
  as incoming carry. The extra unit in $N_{ij}$ is thereby included.
* Use endpoint comparisons, neighboring flag XORs, and rank XORs,
  then reverse the comparisons. Select the previous endpoint by
  unary rank lookup. The [inverse modular adder](direct-clifford-cost.md#one-shared-phase-gradient)
  costs $34h$. The controlled Hadamard uses $U Z U^\dagger$ with
  $U=SHTHS^\dagger$, controlling only the $Z$. Charge 13 gates.
* On the column side add one further record lookup, a signed gap
  and log sum, the byte exponentiation charge, increment, full
  $(m+1)$-by-$d$ product, a shift and one comparison. Both sides
  of the comparison fit $P+m+2d+e+6$ bits. The launch reserves
  an additional $200(m+a_0+d+1)$ for signal controls, including
  the controlled Hadamards, miss flags, sign and rejection.
* Use $2t+1$ launches of each orientation counting their inverses,
  $2t$ signed zero tests on the coin, non-source rank and three
  miss/rejection bits, and one controlled output swap. Each zero
  test fits $32(m+a_0+4)+8$ using an AND chain and its adjoint.
  The remaining allowance $50(a_0+1)$ covers a slot/degree
  comparison with its inverse.

The [tests](../../../tests/test_local_particle.py) exercise the
entire Boolean launch after the Hadamards, including threshold
boundaries, negative signs, private misses, dirty signal words,
disabled controls, padded ranks, cleanup and the inverse. They
also check controlled Hadamard phases, compare emitted gate
counts to the charge, test the 80-bit thresholds against decimal
products and verify the singular-plane error through $K=141$.
They do not emit the surrounding table, setup and wedges together
with all repeated reflections.
