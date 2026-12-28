# Projected inverse induction for children with a saved right tableau

The [counter](../../../experiments/packed_children.py) uses a promise
specific to the [carrier extraction](../routing/carrier-resources.md#2-what-is-called-by-an-extraction)
in the one-grid compiler. Half of the full-width Fourier children and
all the children at the staircase cut have a prescribed **second**
tableau available from independent, immutable controls. In these
calls inverse induction can isolate one predecessor by projecting the
first tableau. Its normalization is a dimension ratio, which often
saves many amplification rounds. All members of a coherent
superposition still execute the same public number of gates.

At capacity $v$ the promised transform has gate bound
$O(v^{9/4}\operatorname{polylog}(n/\epsilon))$, including clock
decoding. The $4m$ unrestricted full-width children still require
their original price. In particular this argument gives no new
exponent for the general QFT.

For $n=10{,}000$, five chunks per side and channel error $10^{-6}$,
the former [packed clock](packed-table-cost.md) charges
$11{,}105{,}513{,}450{,}482{,}560$ standard Clifford+$T$ gates for
the direct children. The revised charge is
$7{,}572{,}400{,}846{,}687{,}480$, a 31.8% reduction with the
same CORDIC generator. At $125{,}000$ and twelve chunks the saving
on these children is 38.6%. These are analytical construction prices
for that component. They exclude the external actions, shared gradient
and other grid work.

## 1. The right-index promise

For a copy $J$ of the real irreducible $\nu$ in the carrier, write
$d_\nu$ for its dimension. Schur orthogonality gives
$$
 E J|j\rangle =
 \frac1{\sqrt{d_\nu}}\sum_i |\nu,i,j\rangle J|i\rangle,
 \qquad E=(F\otimes I)\frac1{\sqrt{a!}}\sum_{g\in S_a}|g\rangle D(g).
$$
For prescribed $j$, implement $F^\dagger$ on the **entire** subspace
spanned by $|\nu,i,j\rangle$ with $i$ arbitrary. Its physical adjoint
then implements $F$ on the image of this subspace. In particular the
input of $F$ inside $E$ is in that image tensored with the carrier,
by applying $F^\dagger\otimes I$ to the displayed right side. This
also proves the same clean error bound for the opposite direction
by unitarity, including on entangled copies.

Use the original [grid order](../routing/slab-free.md#2-one-switch-in-the-full-grid).
There are $m$ chunks per side, each with public capacity $w$.
At the input, $E$ saves an arbitrary index and $E^\dagger$ installs
an initial seed. At the output $E$ acts on the final seed and
$E^\dagger$ restores the arbitrary index. Thus $4m$ full-width
calls still use unrestricted direct induction. Of the others, $2m$
use a row-reading seed and $2m$ a bandwise column-reading seed.
The latter traverses the dyadic row bands in increasing order and
reads each one down columns. Each cut rank further uses $4m$ known
calls, with a row or column seed on a translated straight diagram.
The two single-diagram readings have identical public costs by
transposition. The counter may keep an unrestricted call when it
has the cheaper ceiling.

Control the known calls by the saved shape and the fixed orientation.
At the cut the saved shape also specifies which band occupies the
rank. Seed labels and all prefix diagrams are functions of this
information. Never copy an unknown right tableau and then assume
that it can be erased. The seed and shape in the Fourier output
are erased or written by XOR against this independently available
information. The only mutable tableau inside the child is the first
one. The extraction's regular or supported action is unchanged.

## 2. A projected inverse column

At a live stage of size $a$ let $\mu$ be the prefix diagram of the
prescribed word and $\lambda$ its predecessor. Write $z=(i,j)$ for
the known last box, $\Pi_z$ for deleting that box from a tableau
whose last label is there (zero otherwise), and
$R=d_\mu/d_\lambda$. The relevant inverse induction isometry is
$$
 V_z |Q\rangle =
 \sqrt{\frac{R}{a}}\sum_{t=1}^a |t\rangle
       \Pi_z\rho_\mu((t,\ldots,a)^{-1})|Q\rangle .
$$
These are orthonormal columns of the adjoint of the
[ordinary induction matrix](../hexagon/grid.tex). Their codomain
can be strictly larger than their domain.

Choose an odd $c\ge3$ with $c\ge(11/7)\sqrt R$ and put
$\theta=\pi/(2c)$. Then $\sqrt R\sin\theta\le1$.
A wave $W$ prepares a uniform tag, rotates a flag to have
zero-amplitude $\sqrt R\sin\theta$ and performs the controlled
inverse transversal on $Q$. With the last box retained, projection
onto flag zero and last label at $z$ gives exactly $\sin\theta\,V_z$.
Use reflections $R_I,R_J$ equal to plus one on the initial and good
sectors and minus one on their complements. The sequence
$$
 (-W R_I W^\dagger R_J)^{(c-1)/2}W
$$
has precisely $c$ waves. It maps every source column into its
desired good column with coefficient $+1$. Indeed the good and bad
parts, each divided by its common norm, form two orthogonal
isometries. On every corresponding two-plane the displayed product
rotates the starting angle $\theta$ to $c\theta=\pi/2$.
This calculation does not require a surjective $V_z$.

Throughout these waves the first tableau is standard with fixed
shape $\mu$. On the enlarged space with arbitrary tags and flags
test only blank tag and blank flag for $I$, and the flag and final
row for $J$. In a known shape the last row determines the last box.
Test the full row and column if desired. A tag outside the legal
range selects identity. Young generators preserve the entire
standard sector and their arithmetic is cleared. The target
reflection may include unused tag values since the launched columns
have no ideal support there. At the end clear the known last box by
XOR, move the tag to digit $a$, and continue at $\lambda$.
Use zero-based tag codes during the wave and restore the one-based
factorial digit when writing it. Size one is deterministic, size zero
is identity, and labels beyond a coherent size stay blank.

## 3. Upper bounds on the dimension ratios

The hook formula gives $R=a\prod h/(h+1)$ where $h$ runs through
the **old** hook lengths above and to the left of $z$. For a family
$h_t=b_t+x+1-t$, $1\le t\le x$, with
$b_1\ge\cdots\ge b_x\ge0$ and $\sum b_t\le A$, we use
$$
 \prod_t \frac{h_t}{h_t+1}\ \le\
 \frac{A+x}{A+x+x^2}.
$$
Indeed the logarithm of $h/(h+1)$ is increasing and concave.
Averaging the $b_t$ increases the sum of these logarithms. To see
this, compare each term to its tangent at $A/x+x+1-t$. The slopes
are positive and increasing with $t$, whereas the deviations
$b_t-A/x$ are decreasing with nonpositive total. The tangent
correction is therefore nonpositive. The averaged product telescopes.
An empty family contributes one.

In row order the left hooks have product $1/j$ because the row is
the bottom one. The preceding rows have excess lengths above $j$
summing to $a-ij$. For $i>1$ set $u=a-ij+i-1$. Thus
$$
 R\le\frac{a u}{j[u+(i-1)^2]} .
$$
Row one has $R=1$. For column reading transpose the pair $(i,j)$.

For bandwise column order take $r$ the highest power of two at most
$i$ and $k=i-r+1$. The $k-1$ preceding rows in this band stop at
column $j$, giving a factor $1/k$. The earlier bands have $r-1$
rows with excess lengths summing to at most $a-ij$. Their old hooks
gain another $k-1$ from the current band. Put
$u=a-ij+(r-1)k$. Each left column has height at most $2r-1$, and
the sum of the excess heights over $i$ of those columns is at most
$a-ij$. With $v'=a-ij+j-1$ this gives for $i>1$
$$
 R\le\frac{a u}{k[u+(r-1)^2]}
 \min\left\{\frac{r-k+1}{r-k+j},
       \frac{v'}{v'+(j-1)^2}\right\}.
$$
The second fraction in the minimum is one when $j=1$. Row one
again has $R=1$. In every case call the bound $\bar R(a,i,j)$.
It is nondecreasing in $a$ for fixed box and at most $a$. Use
the least odd integer at least $\max(3,(11/7)\sqrt{\bar R})$.
The counter evaluates it by integer squares, so $c\le2\lceil
\sqrt a\rceil+1$ and the usual child precision budget suffices.

## 4. Public clock

For capacity $v$ partition the stages into descending intervals
$(L,H]$, starting at $H=v$, taking $L=\max(1,\lfloor5H/8\rfloor)$
and continuing with $H=L$. Round $H$ up to $H'$ on a mesh of
$2^{\max(0,\operatorname{bitlength}(H)-5)}$. Each live stage in
the interval uses a **distinct** box with $ij\le H'$. Sum the
$H-L$ largest wave counts calculated at $H'$ over those boxes.
Take the smaller of that sum and $(H-L)$ times the wave count
at the crude ratio $H$. This is a public tick ceiling $T_{LH}$.
The sweep charges $H-1$ physical generator slots per tick.
Rounding the calendar cap does not enlarge a generator sweep.

On unchanged seed data precompute the cumulative wave counts of
these stages, assigning zero to stages beyond the actual size.
Each tick scans the relevant interval and selects the stage
containing its public time. The local offset parity gives $W$
or $W^\dagger$, including the two reflection controls and iterate
sign. The last wave writes the tag and clears the known box.
The padded suffix disables all updates exactly. The directory is
reversed from the seed at the end. Neither clocks nor controls
depend on the first tableau or on a consumed digit.

A forward wave implements the inverse transversal by a sweep
in increasing generator index, with $s_j$ enabled for $t\le j<a$.
For an inverse wave conditionally reverse the order of the $H$
physical slots before and after the same sweep. Physical pair
$j,j+1$ now holds logical labels $H-j+1,H-j$. Swap these two
under the inverse control before the generator and back after it,
and use $t\le H-j<a$. Thus even the diagonal signs and singleton
cases have their original logical orientation. Gates outside the
live sweep use safe disabled arithmetic. The uniform and flag
preparations have separate before/after ports. The inverse wave
uses their adjoints.

### Cost of the promised transform

It suffices to sum the wave counts over **all** candidate boxes
$ij\le H$ and absorb the bounded enlargement from $H$ to $H'$.
There are $O(H\log(2H))$ such boxes, so the additive constant from
rounding wave counts to odd integers fits $O(H^{5/4})$. In the row
case $u\le H$ gives
$$
 \sqrt{\bar R(H,i,j)}
 \le \sqrt{H/j}\min\{1,\sqrt H/(i-1)\}
$$
using one for the minimum at $i=1$. Sum over $j\le H/i$,
then over $i\le\sqrt H$ to get $O(H\sum i^{-1/2})=O(H^{5/4})$.
The remaining rows cost
$O(H^{3/2}\sum_{i>\sqrt H}i^{-3/2})=O(H^{5/4})$ as well.

In the bandwise column case keep only the bound
$\bar R(H,i,j)\le(H/k)\min(1,r/j)$ from the horizontal hook
product and the $k-1$ internal vertical hooks. It also covers
the first row. For a fixed band $r$ sum over $1\le k\le r$
and $1\le j\le H/r$. For $r\le\sqrt H$ the $j$ sum of
$\sqrt{r/j}$ costs at most $2\sqrt H$, giving $O(H\sqrt r)$
per band. For $r>\sqrt H$ use one instead, giving
$O(H^{3/2}/\sqrt r)$. Each dyadic sum is geometric with total
$O(H^{5/4})$.

One tick uses $O(H)$ generators and at most $O(H)$ controller
records. Sum over geometrically decreasing $H$ to obtain
$O(v^{9/4})$ such operations. The hook products, table of public
constants, cache and clock setup use $O(v^2\log(2v))$ word
operations. Word sizes are polylogarithmic in $n/\epsilon$.
Retaining the prefix arrays and arithmetic histories can use
quadratic space up to those logarithms.

## 5. Precision

Retain the [existing child allocation](shared-table-cost.md#2-assembly-and-precision).
Let $\eta$ be the assigned column tolerance, $p$ the rotation
precision, $b$ the weight bits, and $K_w$ the direct corner cap.
Start the product for $R$ at $a\,2^b$, multiply by each old
hook and divide by the incremented hook with downward rounding.
Every update contracts absolute error. The integer result $Y$
has $0\le R-Y2^{-b}\le(a-1)2^{-b}$. Choose the public integer
$B_c$ within one of $2^b\sin^2\theta$. The counter's reference
encloses $\pi$ by Machin's formula with alternating remainders
and encloses $(1-\cos(\pi/c))/2$ at both endpoints by the
alternating cosine series. The midpoint word is accepted only
after checking both endpoint errors using rationals.

Use $\lfloor YB_c/2^b\rfloor$ against denominator $2^b$ for the
flag. Clip at one if necessary. These words fit the original
direct mass width. The probability differs by at most
$(2a+1)2^{-b}$. The half-angle discrepancy for two probabilities
at distance $\delta$ is at most $\arcsin\sqrt\delta\le
(\pi/2)\sqrt\delta$ by the sine difference formula on the first
quadrant. Since $2^{-b/2}\le\eta/(16K_w)$ and
$K_w\ge\sqrt{2a}+1$, this costs less than $\eta/8$.
The at most $a-1$ active generators, $\lceil\log_2 a\rceil$
uniform-tag angles and flag rotation cost at most $2\cdot 2^{-p}$
each by the direct rule. Together they fit the remaining column
budget. This bound applies to a whole forward or inverse wave
on the standard sector with arbitrary tag and flag, using the
ideal gradient. In particular each public digit level is a
direct sum of rotations on prefixes. All generator rotations,
including their rounded versions, preserve the standard sector.
One may also telescope through the ideal waves, so no bound on
a later stage with a malformed deleted box is needed.

The wave count at each stage fits the original
$4\lceil\sqrt a\rceil+1$ error multiplier. Different sectors of the
unchanged shape controls are orthogonal, including those with fewer
waves. Idle slots have all target operations disabled. Telescope
on the ideal outputs of successive extractions and use the
single shared gradient preparation and its adjoint as before.

## 6. Finite gate allowances

Use $s=\operatorname{bitlength}(n)+2$, $C_1$ and $H_p$ from the
[direct prices](direct-clifford-cost.md#gate-ceilings), with
[normalized rotations](normalized-angles.md) if cheaper. All
Clifford and $T^{\pm1}$ operations have unit price. The optional
phase cancellation applies to read-only angle tapes exactly as
in the direct compiler.

* For two lists of up to $a-1$ old hooks at each stage, allow
  $1000s+100(s+2)(b+2s+1)$ gates per factor per direction.
  Increment the appropriate earlier row and column counts in
  prefix arrays as the prescribed labels are scanned. Retain the
  old arrays through the clock. Above the new box use hook
  $\lambda_t-j+i-t$, and to its left use
  $\lambda'_t-i+j-t$. A live test, count update, two differences,
  addition, increment, validity and two selects to a safe $1/1$
  fit the first term by the direct arithmetic prices. A $(b+s)$-bit
  accumulator times an $s$-bit factor and restoring division on
  $s+2$ bits fit the second. The counter doubles for erasure.
* For stage $a$ include one equality lookup per public pair
  $ij\le a$ of the wave count and sine-square word. The total
  number is at most $v(v+1)\operatorname{bitlength}(v)/2$ by
  dyadic grouping of the harmonic sum. In each direction allow
  $120s+b+1$ gates for two coordinate equalities, a live mask,
  constant XORs and predicate clearing. The final product and
  reversal take $100(b+s+2)^2$ by shifted partial products.
  Price one full dynamic probability rotation per stage for
  computing its angle and reversing later, keeping the angle word
  through all its waves. Its kick is overcharged separately.
  Allow $10000s$ per stage for count addresses, prefix times
  on $2s$ bits, flags and initialization
  of the next row and column. The two untouched new entries of
  the growing prefix arrays can start at zero before the update.
  Use the retained angle in place. Clipping is implicit in the
  probability circuit, which implements identity for a numerator
  at least the denominator. The unclipped numerator still fits
  $b+1$ bits by the probability error bound.
* The initial first-tableau column cache is the inverse of its
  ordinary erasure. Use $4S(\operatorname{pow2}(2v))+20000sv$
  for the cache and seed transfers, using the same sort price
  as the direct counter. The saved-shape router already names
  the deterministic seed. Its two coordinates are available
  from the within-row ranks in the same cache routine.
* Each tick scans $H-L$ records. For one record budget
  $2000s+50(p+1)+4s(p+1)$ including erasure. Compare the public
  tick against both $2s$-bit endpoints, form parity and last flags,
  select stage, coordinates and angle, and on the final predicate
  swap out the tag and clear the addressed last box. A dynamic
  angle copy and reversal use $30(p+1)$ gates. Public partial
  angles indexed by the selected stage need at most $s(p+1)$
  CNOTs each way. Two $2s$-bit comparisons, parity and last
  tests, conditional copies or transfers on ten $s$-bit words
  and their erasure fit $2000s$. Keep only the selected stage's
  fields during the wave. All timing predicates clear from the
  immutable directory.
* Each of two tag/flag ports gets
  $(s+1)(H_p+500s+4(p+1))$. For a uniform tag use at each binary
  level the single public partial angle at the last partial
  prefix, the balanced angle on complete prefixes, and identity
  elsewhere. The selected stage supplies the boundary bits.
  Zero-width padding and the deterministic digit are handled
  exactly. Another $1000s^2$ per tick covers the reflections,
  iterate sign, live tests, digit conversion and local flags.
  Each generator receives $C_1(2s,p)+200s^2+6000s$. Beyond the
  original $5000s$ linear term, reversing both $H$-slot lists,
  orienting each pair and computing the alternate tag predicate
  need at most six controlled two-word swaps and four comparisons
  with their reversal per generator. These fit $1000s$.

The [tests](../../../tests/test_packed_children.py) check exact
hook ratios and all three schedules through area fifteen, include
incomplete bands and zero-extension, and compare dense inverse
columns through five boxes with independently multiplied Young
matrices. The dense check includes the rejected component, the
iterate signs and every permutation. The clock and gate allowances
are analytical. A complete reversible emitter and end-to-end Lean
verification remain open.
