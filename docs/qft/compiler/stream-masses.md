# Streaming the interlacing masses one row at a time

The [reversible emitter and counter](../../../experiments/stream_masses.py)
give two finite-size alternatives to the [normalized table](normalized-masses.md).
Both use the same prefix fields and relative mass accuracy as the
[adjacent walk](adjacent-boxes.md#4-a-common-precision-budget).
For the star at $n=1{,}250{,}000$, $K=1581,d=22,b=80$ the counts are

| Schedule | Build and erase, exact CCX | Phase cancellation | Peak table qubits | Table qubits retained across uses |
| --- | ---: | ---: | ---: | ---: |
| Original | 1,646,399,760,656 | 1,083,152,651,336 | 47,741,666,429 | 47,741,666,429 |
| Narrow gaps, retain work | 821,547,252,580 | 534,983,722,072 | 18,691,748,597 | 18,691,748,597 |
| Narrow gaps, stream work | 1,642,788,982,008 | 1,069,772,077,284 | 11,486,625 | 2,889,328 |

The gate columns count elementary Clifford+$T$ gates. They exclude
the user of the table. The workspace columns exclude the input wires
and include all outputs, alignment, arithmetic, and scratch for this
subroutine. The streamed variant uses over 4,000 times fewer wires in
this example. Its gate advantage over the original is small and
does not hold at every size. Both variants still update quadratically
many gaps in $K$. They address the memory and gate constants at finite
sizes, outside the asymptotic three-halves proof.

## 1. Using shape area to shorten gaps

After translating by $n$, write the finite nodes of either list as
unsigned $d$-bit coordinates in $[0,2n]$. In the proof of the width
bound subtract this translation. Use the strict interlacing order
of the [open cell](open-cell-cost.md#2-read-the-geometry-from-parity),
or of the [signed deletion](../induction/local-circuits.md#elementary-signed-run-conversion)
after transposing a vertical strip. In either list, for either sign,
the $r$th largest magnitude of that sign is at most
$$
 B_r=\max\left(0,\left\lfloor\frac{n-3r(r-1)/2}{r}\right\rfloor\right).
$$
Assign zero to the nonnegative sign. To prove the bound, charge
the $j$th largest magnitude $u_j$ in the selected list and sign to
a distinct line of a single diagram of size at most $n$, of length
at least $u_j+j-1$. Here is the assignment, with physical rows
indexed from one.

* For a star, the finite free labels are $x_i=S_i+1-i$ and
  $y_i=R_i-i$. Within either free list the underlying row lengths
  are distinct. Indeed two equal lengths would give a consecutive
  string of sites of the full list, with no possible exclusive
  opposite site strictly between the two free ones. For positive
  or zero labels use the row itself. The row index is at least $j$.
  For negative $x_i$, the strict inequality $y_{i-1}>x_i$ in the
  full weak order gives $R_{i-1}>S_i$. Charge column $S_i+1$
  of $R$, whose height is at least $i-1=|x_i|+S_i$.
  This includes the bottom sentinel when it is free. For negative
  $y_i$, use column $R_i$ of $R$, of height at least
  $i=|y_i|+R_i$. A free $y_i$ requires $R_i>S_{i+1}$.
  In each negative case the column indices increase with $j$.
* For a horizontal strip $\mu/\lambda$ the two labels from a
  changed row are $x_i=\mu_i-i$ and $y_i=\lambda_i-i$.
  Changed rows have distinct lengths in each shape, by horizontal
  interlacing. Use rows for nonnegative labels and columns $\mu_i$
  and $\lambda_i+1$ of $\mu$ for the corresponding negative labels.
  Both columns have height at least $i$. This proof applies after
  each shortening, including when an interval vanishes.

In a given list the successive sites are separated by at least two.
Thus $u_j\ge u_r+2(r-j)$ for $1\le j\le r$. Summing the charged
lengths gives $n\ge r u_r+3r(r-1)/2$.

**Coherent alignment.** Let $k$ be the active count on the first
list, $N=2K-1$ for the star and $N=2K$ otherwise. Keep negative
sites in place. Move nonnegative sites of both lists up by $K-k$
slots within their own lists. Every active nonnegative site has
enough room, since the star's second list has one less live entry
and one less slot when $k>0$. For $k=0$ all sites are disabled.
The combined order still interlaces on its active subsequence.
In the combined $N$ slots, indexed from zero, this moves every
nonnegative site by $2(K-k)$ and leaves a single inactive middle gap.

For positions $i<j$ put $D(t)=B_{1+\lfloor t/2\rfloor}$ and
$$
 h_{ij}=\max(1,\operatorname{bitlength}(D(i)+D(N-1-j))).
$$
A live negative site counts from the low end of its list, and a
live nonnegative site from the high end. Hence the gap is at most
$D(i)+D(N-1-j)$, even when the two sites have the same sign.
Subtract the two **low** $h_{ij}$-bit slices modulo $2^{h_{ij}}$.
The translation cancels and the nonnegative result fits. Mask the
gap to one if either slot is disabled. All pair widths are public.
For arbitrary interlacing inputs without a shape-area promise,
omit alignment and use $h_{ij}=d$ throughout.

Each list uses a cyclic controlled shift padded to $a=2^z$ slots.
Rotating by $2^j$ has $2^j$ cycles, so one barrel requires
$az-a+1$ controlled record swaps. Build the nonnegative part
including live bits, rotate and XOR in the negative part. After
forming the masses, copy the negative ones under their original
masks, inverse-rotate the entire mass array and copy the nonnegative
ones under their original masks. Then scan in the original order.
Unmatched and inactive outputs are zero. The counter sums widths
by binary searches on $D$, since the number of partners of a fixed
slot reaching each bit threshold is a pair of prefix counts.

## 2. Odd mantissas and signed multiplication

For relative tolerance $2^{-b}$ take
$$
 p=1+\lceil\log_2(2K(2^{b+1}+1))\rceil.
$$
Start **both** mantissas at $2^{p-1}+1$ with equal exponents, so
their common scale cancels. At each gap, multiply exactly, shift to
the top $p$ bits as in the [normalized recurrence](normalized-masses.md),
then set the least significant bit to one. This changes the retained
mantissa from the exact normalized product by at most one unit,
in either direction. The leading bit stays one. With
$\delta=2^{1-p}$, the relative quotient and its reciprocal are
each at most
$$
 \left(\frac{1+\delta}{1-\delta}\right)^K
 \le (1-2\delta)^{-K}\le(1-2K\delta)^{-1}
 \le 1+2^{-b-1}.
$$
The same modular exponent difference and final quotient rounded
on the $b+2d$ fractional-bit grid thus meet the original relative
error guarantee $2^{-b}$. Each gap of one acts exactly as identity.

Let $g$ have width $h$ and zero bits outside $[0,h)$. Use radix-4
Booth digits $a+v-2t$ with $(a,v,t)=(g_{2j-1},g_{2j},g_{2j+1})$
for $0\le j\le\lfloor h/2\rfloor$. This includes the top carry.
Summing the digits times $4^j$ gives $g$. For a multiplicand $m$,
form $m$ and $2m$ contributions by masking with the mutually exclusive
flags $a\oplus v$ and $\neg(a\oplus v)\land(v\oplus t)$. Complement
the row and set carry-in when $t=1$. Add the previous signed
accumulator, emit the two low bits and sign-extend the rest.
For $r=2j+2$, the signed digit sum so far represents the low $r$
bits of $g$ interpreted in two's complement. Before emitting this
row's low pair, the accumulator equals the floor of that signed value
times $m/2^{r-2}$. Its magnitude is at most $2m$, so $p+2$ bits
suffice.

For odd normalized $m$ the first digit, when negative, has magnitude
one or two. Its product is nonzero modulo four. Therefore the carry
that completes its two's complement cannot enter bit two. The
first row needs a single carry AND. The two known end bits of $m$
also turn their masked products into CNOTs. The first-moment
multiplication omits both specializations. The emitter uses the
original binary multiplier at any public width where that costs
fewer gates under the exact CCX convention.

## 3. Reversible schedule and checks

Let $A$ charge alignment and inverse output routing in one forward
build, $F_i$ the row tape including gap preparation, normalized
updates and division, and $S_i$ the prefix step including the
coordinate product. For $r$ output rows write $u=b+4d+1$ and
$P=u+\operatorname{bitlength}(K)$. A full prefix has $w=2P+d$
bits. For signed deletion use only first-list masses and their
ordinary prefix, so $r=K$ and $w=P$.

* Retaining all histories through the controlled use costs
  $2(A+\sum_i(F_i+S_i))$ gates, including the adjoint.
* In the streamed build compute each row into a recyclable bank,
  copy its $u$ bits, and apply its adjoint immediately. For each
  prefix step, copy $w$ bits and do the same. During erasure use
  the physical adjoint of the **whole** build, so the cost is
  $2(A+2\sum_i(F_i+S_i)+r(u+w)\,\mathrm{CNOT})$. The extra work
  bank is the largest single row or prefix step, whichever is larger.
  The persistent bank contains alignment, the mass words and the
  inclusive prefixes. At the call boundary the work bank is clean.

The phase-cancelled price uses the
[nine-gate word](direct-clifford-cost.md#one-shared-phase-gradient)
on Boolean tapes and their actual adjoints. Every use in between
preserves those basis controls. Erase the complete table before
changing the geometry or shortening a strip.

The [tests](../../../tests/test_stream_masses.py) check the area
bound on small stars and strips, numerical error against exact
gap fractions, radix-4 products with both signs, public width
histograms, and actual emitted gate and wire counts. They invert
the tables on padded inputs and verify the advertised recyclable
bank is zero. Large totals use the symbolic counter.

~~~python
from experiments.normalized_masses import Layout
from experiments.stream_masses import plan

for stream in (False, True):
    price = plan(Layout(1581, 22, 80), area=1_250_000, stream=stream)
    print(price.gates.total, price.gates.relative_total, price.peak, price.retained)
~~~
