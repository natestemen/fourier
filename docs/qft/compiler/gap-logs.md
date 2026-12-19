# Grouped constant reads for star logarithms and axial angles

19 December 2026. The [log table](../../../experiments/gap_logs.py)
supplies both [the uniform-rank walk](uniform-particle.md) and
[the common-interval walk](local-particle.md). It has a literal
reversible emitter. At $n=9{,}999,K=141,d=15,b=61$ the standard
ceiling is 2,187,647,742 elementary gates for computation and
erasure and 39,455,179 fresh qubits. These numbers cover only the
star logarithms. The signed interfaces still need their own tables.
The same lookup method applies to the Young generators and makes
the direct competitor substantially cheaper too.

## 1. One term for both endpoints

Use the [star order](exterior-resources.md#1-interface-and-bounds)
with $N=2K-1$ finite slots and the star implicit, at common
translation $n$. Associate a positive sign with $x$ and a negative
sign with $y$. For each unordered pair of live nodes at distance $D$,
add $\log_2 D$ to **both** endpoint accumulators if the signs
differ. Subtract it from both if their signs agree. Every numerator
and denominator factor in $\alpha_x^2$ and $\beta_y^2$ occurs once.
A disabled pair has contribution zero. There is no exponentiation,
division, or prefix calculation on this path.

Let $f=b+\lceil\log_2 N\rceil+3$, $e=\operatorname{bitlength}(4d+4)$.
Use the [public integer logarithm](fast-log-masses.md#3-precision-and-public-constants)
with error at most two units at $f$ fractional bits. Initialize each
accumulator with half an output unit. After summation drop $f-b$
low bits. The absolute log error is at most
$$
 2(N-1)2^{-f}+2^{-b-1}<2^{-b}.
$$
The exact logs are within $[-2d,2d]$ by interlacing. Thus addition
modulo $2^{f+e}$ followed by reading the high $b+e$ bits as a signed
integer is valid even when intermediate sums wrap. The table is
read-only, so all the history is cleared by the physical adjoint.

## 2. A bound on the possible gap

Use the [sign alignment](stream-masses.md#1-using-shape-area-to-shorten-gaps)
on both coordinate lists, leaving any padding between the negative
and nonnegative nodes. Index the left endpoint from the left by $l$
and the right endpoint from the right by $r$, starting at zero.
With $u=1+\lfloor t/2\rfloor$ put
$$
 B(t)=\max\left(0,\left\lfloor\frac{n-3u(u-1)/2}{u}\right\rfloor\right).
$$
The earlier bound is $B(l)+B(r)$. For equal signs the larger of the
two suffices. For opposite signs let $q=\lfloor(l+1)/2\rfloor$,
$p=\lfloor(r+1)/2\rfloor$. There are $q$ negative $y$ sites at least
as far out as the left endpoint and $p$ nonnegative $y$ sites at least
as far out as the right endpoint. Sign alignment preserves these
outer ranks.

Write the two endpoint magnitudes as $a,b'$ after removing the
translation. Each free $y_i=R_i-i$ has $S_i\ge R_i>S_{i+1}$.
In $S$ its column $R_i$ has height $i$. For the $p$ positive-side
sites, the $j$th largest forces a distinct row of length at least
$b'+2(p-j)+j$, since distinct $y$ sites are at least two apart.
The negative-side sites force $q$ distinct columns of heights
at least $a+2(q-j)+j$. At most $pq$ boxes were counted twice, hence
$$
 n\ \ge\ qa+pb'+(3p^2-p+3q^2-q)/2-pq.
$$
When $pq>0$, divide the remaining area by $\min(p,q)$ and round
down to bound $a+b'$. Take the larger of this bound and the
same-sign bound, then the smaller of that and the original bound.
For $pq=0$ keep the original bound. The resulting cap $U$ depends
only on the public slots. Compute the difference of the low
$\operatorname{bitlength}(U)$ bits, masking it to zero unless both
slots are live. Omit pairs with $U<2$ since $\log_2 1=0$.

## 3. Public table read by groups of indicator bits

For a function from $0,\ldots,U$ into $w$-bit words, split the
address of width $a$ into $h$ high bits and $a-h$ low bits.
Decode each part into indicators by splitting a live parent into
right = parent AND bit, then XORing right into parent. This uses
one X and $2^u-1$ each of CX and CCX for $u$ address bits.
There are $m=2^{a-h}$ low indicators and $\lceil(U+1)/m\rceil$
nonempty rows of the public table.

Partition the low indicators into consecutive groups of size at
most $g$. For a fixed row and output bit the contribution of a group
is the parity of a *public subset* of its indicators. Visit every
nonempty subset once. For a group of length $z$, take its potential
highest set index $j$ in descending order. Keep indicator $j$ as
the accumulator, walking the lower $j$ indicators through reflected
Gray order. Each step needs one CX and those lower controls have
not yet been changed. This costs
$\sum_{j<z}(2^j-1)=2^z-z-1$ CX. At each parity, XOR into every
row bit needing it. Each row bit costs at most one CX per group,
regardless of subset size. An incomplete last row needs only
the groups it intersects. Select the desired word by one CCX
per row bit if $h>0$, else use the only row directly. The reverse
circuit restores the indicators, including all Gray walks.

The counter tries all $0\le h<a$ and $1\le g\le\min(10,m)$
before execution. Charge each log lookup once, along with a masked
gap subtraction and two out-of-place additions, retaining all work.
Unalign the rounded logs with the same switches as in the product
table. The peak count includes the retained low sum bits, decoder
and row words and both aligned and unaligned copies. The relative
phase version discounts only Boolean work erased after unchanged
controls. This construction targets finite widths. It still visits
quadratically many pairs and the truth tables grow with $n$.

## 4. The same read makes direct induction cheaper

At degree cap $v$, a standard tableau has axial gap at most $v-1$.
Indeed the union of the first row and column bounds the difference
between any two contents plus one. This also bounds action gaps
at the root by $n-1$, using absolute boxes in the ambient diagram.
The [angle emitter](../../../experiments/axial_lookup.py) uses the
same canonical sign flag and controlled phase as the
[direct generator](direct-clifford-cost.md#gate-ceilings).
Use table value zero at gaps zero and one. For $D>1$ evaluate
the [normalized rotation](normalized-angles.md) on $(1,D^2)$
at compile time. With guard width $G$, the two starting coordinates
are $2^j$ and $\lfloor\sqrt{(D^2-1)2^{2j}}\rfloor$, where
$j=G+1-\operatorname{bitlength}(D)$. Apply the identical integer
CORDIC steps and rounding. The error allowance is unchanged.
The table needs only the axial distance already available before
squaring. Drop the square budget, retaining the $5000s$ linear
charge and the separate $1000s$ when a projected child must
reverse the sweep direction.

For the selected split count the CX writes **exactly** by ORing
all the constants of one row in one group and taking the population
count. The count of the angle rotation includes both lookup directions
and the controlled kickback. For $v=9{,}999$, $s=16$, $p=68$ the
standard cost falls from 1,134,584 to 253,826 gates per rotation.
For $v=500$ it is 30,462 at the same precision. All generators
in a given child use its capacity, including masked stages.
The lookup-enabled comparison gives this option to the pure direct
circuit, the children and the action generators, independently taking
the cheaper template for each capacity. It does not optimize individual
stage caps.

The [log tests](../../../tests/test_gap_logs.py) check the joint
bound through area thirteen, literal reads, complete small tables and
adjoints, and a full-width example against high-precision logarithms
of exact integer products. The [angle tests](../../../tests/test_axial_lookup.py)
compare offline indices with the original Boolean arithmetic and
check exact gate counts against emitted lookups.
