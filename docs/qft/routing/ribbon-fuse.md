# Reversing a nearly rectangular skew interval and exchanging dense panels

Three families of actual Young routing operations admit a power
saving over the $\widetilde O(b^{3/2})$ full-scale charge in the
[three-halves schedule](slab-free.md). All use bounded-arity
gates, reversible sorted access and the existing
[short-action circuit](skew-uniform.md#10-binary-refinement-of-the-rounded-endpoint).
There is no additional circuit hypothesis about a whole grid.

* On **any** $b$ consecutive tableau letters whose cells fill a
  bounding rectangle except for at most $t\le b$ cells, the physical
  longest permutation costs
  $\widetilde O(b+b\min\{t,(bt)^{1/4}\})$. This includes the sign,
  arbitrary skew input, superposed endpoints and workspace cleanup.
  A reversal exchanges two panels, with both internally reversed.
  At a carrier turn these internal reversals can be absorbed in
  existing transfers at no extra recursive calls. They also have
  direct circuits on nearly rectangular subintervals, or known
  rectangular row and column seeds.
* On **two vertical signed lists** with $O(\sqrt b)$ total runs in
  an $O(\sqrt b)$-by-$O(\sqrt b)$ frame, one can discard all rows
  occupied in every run and all
  unused rows. Then either keep the remaining cells or use their
  holes. If the shorter list in the chosen encoding has at most $u$
  cells, a stable exchange in the original signed coordinates costs
  $\widetilde O(b+b\min\{u,(bu)^{1/4}\})$. The other list can have
  order $b$ cells. If **both** lists together have at most $d$
  cells in that encoding, a second bound is
  $\widetilde O(b+b^{1/4}d^{5/4})$. [Saturated cuts](#6-saturated-row-cuts-even-at-half-filling)
  give the same bound with $d$ counting just the remaining active
  holes across all blocks, including a quasilinear example with
  half the cells occupied. Transposition gives the horizontal case.
* A vertical list of $O(\sqrt b)$ runs missing at most $u$ cells from its full-height
  columns can cross **an arbitrary other word**, including a list
  of horizontal seeds, in the same balanced frame. A separate
  [chunking argument](#5-dense-vertical-list-against-an-arbitrary-word)
  gives $\widetilde O(b^{3/2}(u/b)^{1/20})$ for $1\le u\le b$,
  including all extra transfers needed for this exchange.

For example, with $b=\Theta(K^2)$ and $t=O(K)$ the first
charge is $\widetilde O(K^{11/4})$. With $d=O(K^{3/2})$ the
second family costs $\widetilde O(K^{19/8})$. The first operation
becomes quasilinear for polylogarithmic $t$ and the second for
polylogarithmic $u$. These are
bounds on the indicated operations. Child transfers, panels
without either promise and the Fourier grid itself remain.
In particular these savings do not establish a smaller
unrestricted QFT exponent.

The [bounded-side refinement](#8-using-the-bounded-side-action)
reduces the balanced reversal and the one-short-list V/V charge
to $\widetilde O(b^{4/3})$ at $t=\sqrt b$ or $u=\sqrt b$.
For an [arbitrary other word](single-hole.md) the corresponding
improved bound is $\widetilde O(b^{11/8})$.

## 1. A rectangular reversal is a signed basis permutation

Let $B=(W^H)$, $L=WH$, and $w_L(j)=L+1-j$. On an ordinary
standard tableau $T$ of shape $B$ rotate the cells by $180^\circ$
and replace every entry $j$ by $L+1-j$. Call the result $T^*$.
Then, with the real positive-off-diagonal Young convention,
$$
     \rho_B(w_L)|T\rangle=(-1)^{W\binom H2}|T^*\rangle .       \tag{1}
$$

The basis permutation conjugates generator $s_i$ to $s_{L-i}$
because rotation negates content differences while the reversal
of the labels negates their order. The positive swapped entry
is unchanged. Irreducibility fixes the action up to phase.
To fix it take the column-reading tableau $C$, fixed by $*$.
Reversing each column acts by $(-1)^{W\binom H2}$. Any permutation
of whole columns in their internal order preserves the column
sign line by normalization of the column subgroup. That line
in $[B]$ is unique by vertical Pieri. Such permutations have
phase $+1$ there. Indeed let $z$ transport the column-reading
numbers to the row-reading numbers $R$ of the same cells.
The coefficient $\langle R|\rho(z)|C\rangle$ is positive
by the [reduced sorting argument](../reductions/one-sided.md#2-an-explicit-clean-fourier-seed-for-every-shape).
Conjugating a whole-column permutation by $z$ permutes labels
within each row of $R$, fixing $R$. Thus the nonzero coefficient
is unchanged and the phase is positive. This proves (1).

## 2. Padding and undoing only the missing letters

The occupied cells of any nonempty skew interval are invariant
as an unordered set. Find their smallest bounding rectangle and
translate to its upper left. The cells are $M/A$ for partitions
$A\subseteq M\subseteq B$ obtained by clipping the original two
endpoints to this rectangle. Relative contents are unchanged.
If only box records are given, in a changed row take its last
column as the outer length, subtracting the row count for the
inner length. In unchanged rows repeat the next lower outer
length for both, or zero at the end. This is valid by the
monotonicity of the original inner and outer lengths. For
$t=O(b)$ these constructions and the inverse placement of the
new letters use $\widetilde O(b)$ gates by sorted joins.
A coherent cap on $t$ is needed for the fast schedule.

Prepend the row-reading word of $A$ and append the row-order
extension from $M$ to $B$. The result is an ordinary rectangle
with $a=|A|$ prefix letters, $b$ real letters and $c=|B|-|M|$
suffix letters. Here $a+c\le t$. Embed and later erase the
padding against the preserved endpoints. In the following
list notation each permutation is its **physical Young action**.
For the three lists $X,Y,Z$ of sizes $a,b,c$ use

1. move the first $a$ tokens to the end, giving $Y Z X$,
2. apply (1), giving $X^{\rm rev} Z^{\rm rev} Y^{\rm rev}$,
3. reverse the first $a+c$ tokens to obtain $Z X Y^{\rm rev}$,
4. move the first $a+c$ tokens to the end, giving $Y^{\rm rev} Z X$,
5. undo step 1, giving $X Y^{\rm rev} Z$.

The resulting group element fixes the virtual labels pointwise.
By restriction the desired action on $M/A$ is exact. No
intermediate virtual shape is assumed to survive an individual
step. In particular it would be incorrect just to delete the
padding immediately after (1).

For a move of a prefix of length $j\le t$, advance it past
successive pieces of size $t$, with a final shorter piece.
On the zero-based window starting at $kt$ use the exchange
of $j$ tokens and $\min(t,\max(0,L-j-kt))$ following tokens.
The window length is at most $2t$, independent of $j$. The
adjoint uses the reversed schedule. Pad the entire word once
with extra row-one boxes to the public cap plus $2t$ if necessary.
All group elements in the window circuit fix unused padding.
For (1) use only the actual rectangle, routing its reversal by
sorting. The term $(-1)^{W\binom H2}$ is computed from its
preserved dimensions. Step 3 fits one window. There are
$O(1+b/t)$ windows for $t>0$. At a public cap $t=0$ only (1)
is necessary. Width and area bounds here and below can be
replaced by comparable public upper bounds.

Each width-$2t$ action costs
$\widetilde O(\min(t^2,b^{1/4}t^{5/4}))$ in area cap $O(b)$.
One may choose the direct adjacent network or the
[rounded binary sweep](skew-uniform.md#10-binary-refinement-of-the-rounded-endpoint)
at compile time. This proves the first claimed charge even
when the **original** ambient area was arbitrarily large.
The primitive itself never calls an action on the full $b$
letters when $t=o(b)$.

### Integrating a reversal with carrier restoration

Use this operation at an exchange of two consecutive groups
of saved carriers. Suppose these have ordered sizes $l,r$.
The full reversal is the stable exchange followed by the
internal reversal of both groups. For one carrier per group
the new index in any transported copy is
$\rho_\alpha(w_l)|p\rangle$ or $\rho_\beta(w_r)|q\rangle$.
Inside a restoration using the extraction
$$
 E_D=(F\otimes I)\frac1{\sqrt{m!}}\sum_g |g\rangle D(g)
$$
replace its controlled $D(g)$ by $D(gw_m^{-1})$. This is
exactly $E_D D(w_m^{-1})$, so it cancels the internal reversal
before the saved index is reinserted. Composing the controls
is a sorted permutation operation. The inverse extraction is
unchanged. With several chunks per side, the full reversal
also reverses their order. For a single pair of **whole**
carriers one therefore uses the five steps before further subdividing
those carriers. For larger lists one must explicitly account
for their changed order or use the trick only at an individual
pair. No reversal of the order of chunks is free in Young
coordinates. If another turn precedes restoration, put this
correction in that turn's first extraction instead.

A concrete instance in the [band schedule](slab-free.md#3-stable-exchange-with-at-most-three-batches-per-chunk)
is the last strict crossing of two middle bands before their
joint turn in step 2. At such a crossing expand
to ordinary words once if needed and apply the reversal with
the modified two extractions. Alternatively do the reversal
while the two ordinary words are still exposed, skipping the
compression for this pair. The [fast strip circuit](../induction/strip-fast.md)
at harmonic length capacities charges $\widetilde O(b)$ for
signed expansion. It can be avoided at an ordinary-word interface.

### Two standalone stable exchanges

* If both **input subintervals** separately have bounding rectangles
  missing at most $t$ cells and the union has the same promise,
  reverse each subinterval first, then reverse the union. Use the
  global area cap $O(b)$ and the same window bound for all three
  reversals. The subinterval calls preserve their individual unordered
  cell sets, so erase their endpoints **before** the last call. No
  condition on the two output cell sets is needed. This works on
  arbitrary vectors in the promised space with no carrier transfers.
* If both **carrier shapes** are rectangles and the carriers have
  the known H or V seeds of the band schedule, their internal reversals
  each give just the sign in (1). Both seeds are fixed by $*$. Apply
  the product of the two signs and reverse the union. Only the union
  needs the physical rectangle promise here. Indeed the two internal
  reversals act by the same scalars in every transported copy by
  equivariance, including coherent sums of skew multiplicities. This
  also works at an isolated H-against-V crossing even when neither
  band will be turned next. At a compressed interface include signed
  expansion and recompression for $\widetilde O(b)$.

Without a way to implement both internal corrections the physical
reversal by itself need not give a stable exchange.

## 3. Remove forced rows and exchange the holes

Consider a chain $\lambda^0=\kappa,\ldots,\lambda^p=\mu$ of
vertical strips, with prescribed lengths $h_1,\ldots,h_p$
including the two lists to be exchanged. Let $b=\sum h_j$.
Rows where $\mu_i-\kappa_i=p$ receive a cell from every run.
Let their count be $f$. Discard these rows and rows with
$\mu_i=\kappa_i$. Write $a_1<\cdots<a_D$ for the remaining
row indices. On this compressed frame set
$$
     \eta^j_i=\lambda^j_{a_i}-a_i+i+C
$$
where the constant $C$ makes $\eta^0_D=0$ when $D>0$.
These are partitions with the original relative contents on
the surviving cells. Their strips have lengths $h_j-f$.
Every shortened path lifts. To check adjacent inequalities
through a discarded row, note that any intermediate original
row satisfies
$$
 \max(\kappa_i,\mu_i-(p-j))\le\lambda_i^j
             \le\min(\mu_i,\kappa_i+j).
$$
An unused or full row attains the same value at the two bounds.
Hence the inequalities to that neighbor are automatic by
monotonicity of both endpoints. The same inequalities apply
to a lifted path since each row moves by zero or one per step.
Adjacent retained rows with no intervening deletion obey
ordinary monotonicity. This proves bijectivity.

If desired replace $\eta$ further by
$$
         \xi_i^j=\eta_1^0+j-\eta^j_{D+1-i}.
$$
These are again partitions. Their strips have lengths
$D-(h_j-f)$, the unselected rows taken in reverse order.
This map too is a bijection. If $D=0$ the reduced chain is
empty. Write $h'_j$ for the chosen compressed lengths and
$x'$ for the new chain at a basis input $x$. The same maps
apply to every ordering of the runs.

Here is the complete phase rule in the increasing-content
gauge. Let $I(x)$ count inversions of the concatenated cells
ordered by runs, each run listed in increasing content.
Order all cells by (content, row) to resolve ties. Use the
same definition for $x'$ in its own geometry. For a permutation
$\pi$ of the runs with no internal reorderings put
$$
  e(\pi)=\sum_{i<j:\,\pi(i)>\pi(j)}
      \left(h_i h_j-h'_i h'_j+
                \frac{h_i+h_j-h'_i-h'_j}{2}\right).
$$
The half difference is always integral. With $U$ the ordinary
physical exchange in signed coordinates and $U'$ the exchange
at the new lengths and endpoints,
$$
      U_{y,x}=(-1)^{I(x)+I(x')+I(y)+I(y')+e(\pi)} U'_{y',x'} .   \tag{2}
$$

**Proof.** Resolve $\pi$ by adjacent crossings. For one crossing
of two V strips of lengths $h,k$, transpose and remove the sign
by the parity relative to (content, row). On each signed vector
the internal order signs cancel. This leaves the signs $I$
at the two boundaries, since relative inversions with exterior
runs are constant through this crossing. The sign twist of the
group element contributes $(-1)^{hk}$. The positive transposed
exchange is
$\mathrm i^{-(h+k)}\exp(\mathrm i\pi H/2)$ by the
[two-run spin identity](square-batch.md#1-a-single-spin-rotation-exchanges-both-runs).
Its free sites are the rows gaining exactly one cell in this
pair, marked by which run received it. No discarded row is free.
The same free sites occur after compression, with all transposed
contents differing by a common translation. After complementing,
their contents are instead reflected around a common center
and every free bit is flipped. The generator
$$
          H=\sum_i X_i\prod_{j\ne i}
                       \sqrt{1-Z_j/(x_i-x_j)}
$$
is unchanged under this simultaneous reflection and bit flip.
Thus the two matrices agree apart from the indicated signs and
the ratio of the powers of $\mathrm i$, giving the summand in
$e(\pi)$. All internal signs cancel along a reduced word. This
also handles zero runs and a completely frozen chain.

### The net sign is always positive

In fact (2) simplifies to $U_{y,x}=U'_{y',x'}$. Use the
following one-crossing check with runs of lengths $h,k$.
Choose the reference order by **decreasing row**, then
increasing column. This agrees with increasing content inside
each V run. Changing the global reference contributes a fixed
sign at both ends which cancels. Write $m_i,n_i$ for the
indicators of selection in the first and second run in a frame
of $R$ rows. Then $I(x)=\sum_{i<j}m_i n_j$ for the pair.

* For removal of full and empty rows, the omitted inversion
  terms are a constant from the $f$ full rows plus
  $\sum_{i\ {\rm retained}}(m_i F_{>i}+n_i F_{<i})$, where
  $F_{>i},F_{<i}$ count full rows on the two sides of $i$.
  Each $m_i+n_i$ is fixed by the pair endpoints. Modulo two
  the variable term is therefore $f(h-f)$. Between input and
  output this changes by $f(h+k)$, exactly the parity of
  $e=f(h+k-f+1)$.
* For pure complementation the new inversion sum is
  $\sum_{i>j}(1-m_i)(1-n_j)$. Adding the old sum gives
  $\binom R2+hk-\sum_i m_i n_i
    -\sum_i((i-1)m_i+(R-i)n_i)$.
  The overlap count and $m_i+n_i$ are invariant. The parity
  change is $(R+1)(h+k)$, equal to that of
  $e=(R+1)(h+k-R)$.

Both transformations separately have positive net sign and
so does their composition. This also proves the rule for
complementing without first discarding any rows.

## 4. Compiling the smaller permutation

Use the sign cancellation of (2) for a stable exchange of two
lists. In a balanced frame
take $p=O(\sqrt b)$ and side lengths $O(\sqrt b)$.
All shortened endpoints have area $O(b)$. Build the row
incidence tables, compress and transform, and erase the old
table by the inverse formulas before proceeding. All totals,
the shortened endpoints and the choice of orientation depend
only on invariant data. Undo the encodings in the output
order. A public cap $u$ on one
shortened list suffices, even when its identity varies. A
direct sum of the two orders of the stable exchange costs at
most a constant factor.

* For a public cap $d$ on **both** shortened lists together,
  expand to ordinary words, act once at width $d$ in area $O(b)$,
  and compress back. Signed expansion costs at most
  $\widetilde O(d b^{1/4})$ by the
  [batched preparation](../induction/skew-calendar.md) on
  length-$O(\sqrt b)$ strips. This uses dyadic length slots
  of total capacity $\widetilde O(d)$ determined by the
  unchanged lengths. With the size-$d$ action the charge is
  $\widetilde O(b+b^{1/4}d^{5/4})$.
* For a cap $u$ on **one** shortened list, after expansion
  exchange it with the other in pieces of length $u$ as in
  §2, using the inverse schedule if the short list starts on
  the right. The conversion charge $\widetilde O(b^{5/4})$
  fits $\widetilde O(b+b(bu)^{1/4})$ for $u\ge1$.
* Alternatively expand just the short list and treat all its
  singletons as H. Move each past all long-list V strips by
  the [local ribbon circuit](../induction/routing.md#local-cost-of-a-mixed-exchange).
  One singleton costs $\widetilde O(b)$ since the long list has
  $O(\sqrt b)$ runs with $O(\sqrt b)$ cells each. The short
  singleton order is preserved in the whole action and so can
  be recompressed. This costs $\widetilde O(b+bu)$ including
  conversion, and at $u=0$ just the signed deterministic map
  (2) is needed.

The phase law is valid beyond balanced frames. The bounds in
this section use the stated frame caps to price the **new**
area and both incidence tables. For two H lists first transpose
the entire physical word and twist by parity in a fixed cell
order. Include the permutation sign and undo this conversion
on exit, as in the [same-sign circuit](square-batch.md).
All calls above admit inverse-polynomial error shares by a gate
hybrid, including adjoints. Classical changes use only exact
integer calculations.

### A balanced example with a large second list

For even $K$ take $K$ runs of length $K-1$ followed by $K$
runs of length $K/2$, all V, in $K$ rows. Every chain in that
frame has $b=\Theta(K^2)$ and the first list has at most $K$
holes. The second can have $K^2/2$. The one-sided bound is
$\widetilde O(K^{11/4})$. These lists can be the column seeds
of two rectangular carriers $(K^{K-1})$ and $(K^{K/2})$.
For instance on a straight prefix, their rowwise sum is a
legal endpoint by appending their column chains. The bound is
uniform over all feasible skew endpoints in the frame.
This permits bypassing the mixed
ribbons at an exchange when both carriers are already exposed
as V seeds. A reseed appearing only to invoke this method must
be charged separately.

## 5. Dense vertical list against an arbitrary word

Take a public frame of height $R$ and width $W$ both $O(\sqrt b)$,
translating the entire skew interval to its bounding rectangle
first as in §2. Assume the V list has $O(\sqrt b)$ runs and
$\sum_i (R-h_i)\le u$ for $1\le u\le b$. The other word can be
any superposition of ordinary words in this interval. For a mixed
H/V exchange, expand all H runs at the start and recompress at
the end. A signed interface of $O(\sqrt b)$ runs with the given
frame bounds costs at most $\widetilde O(b^{5/4})$ even with the
older calendar conversion.

Split the arbitrary word into $m$ chunks of length at most
$v=\lceil b/m\rceil$. Include empty slots if needed. For each
chunk in crossing order do the following.

1. Save the index and install the V seed by the
   [carrier identity](carrier-resources.md#2-what-is-called-by-an-extraction).
   Its shape $\nu$ has width at most $W$. Indeed if $\nu_1>W$,
   its restriction to the first $W+1$ letters contains the trivial
   representation by the row-reading tableau. The physical skew
   space on those letters has no trivial copy, since none of its
   possible subshapes is a horizontal strip of that length.
   The same argument with sign bounds its height by $R$.
   The physical frame is unchanged under every ideal chunk action.
2. Compress the chunk into at most $W$ V strips, of lengths
   $\nu'_j$. Apply §4 to the two V lists, choosing the complement.
   The original list still has at most $u$ holes. In fact
   discarding full and empty rows can only decrease that count.
   The other list after complement has at most $RW=O(b)$ boxes.
   Thus the sweep costs $\widetilde O(b(bu)^{1/4})$ including
   its own conversions. No width requirement on the **individual**
   chunk frames beyond the original global bounds is needed.
3. Expand the transported seed and restore the saved chunk index.
   Each exchange preserves the signed subspace of the moving
   original list. Keep it compressed for the next crossing.
   Equivariance of a stable exchange implies that this implements
   exactly the ordinary action on the arbitrary chunk, with copies
   and entanglement preserved.

Only the full interval endpoints are retained across these steps.
At a transfer recover the current subword by a sorted gather and
discard any noninvariant intermediate endpoint before crossing.
At most $O(b)$ records per chunk are needed for these scans. The
four extraction calls per chunk cost
$\widetilde O(v^{3/2}+b^{1/4}v^{5/4})$ by the size-$v$ Fourier
and rounded controlled actions in ambient area $O(b)$, using
additional area $O(b)$ for temporary first-row padding. In
particular the count of calls grows with $m$. Taking
$m=\lceil(b/u)^{1/5}\rceil$ gives the total charge
$$
 \widetilde O\left(b^{3/2}m^{-1/4}
                    +m b(bu)^{1/4}\right)
      =\widetilde O\left(b^{3/2}(u/b)^{1/20}\right).
$$
At $u=\sqrt b$ this is $\widetilde O(b^{59/40})$. The same
proof with the singleton option of §4 and
$m=\lceil(\sqrt b/u)^{4/5}\rceil$ gives
$\widetilde O(b^{7/5}u^{1/5})$ for $1\le u\le b^{1/3}$.
At $u=0$, the first list is just a sequence of full columns.
Regard the other word as singleton V runs in (2). Every first-list
run then has zero complementary length. The complementary chain
is unchanged and its two inversion signs cancel. Shift the other
word horizontally across the full columns and rebuild those
columns at their new endpoint. By the cancellation in §3
there is no sign computation. This takes $\widetilde O(b)$
on the ordinary word interface.

## 6. Saturated row cuts even at half filling

In the two-list V problem of §3, put $c_i=\mu_i-\kappa_i$.
Order the rows by decreasing $c_i$, breaking ties by physical
index. This is an order for selecting sets of rows only. Every
subdiagram retains its **original** physical order. For the
first $a$ rows $A$ of this list we have the Gale–Ryser inequality
$$
             \sum_{i\in A}c_i\le\sum_j\min(a,h_j).
$$
Cut at every equality, including zero and the total height.
For consecutive cut locations $l_s,r_s$ let $D_s=r_s-l_s$ and
use the corresponding block of rows. Then run $j$ selects
exactly
$$
          h^s_j=\min(h_j,r_s)-\min(h_j,l_s)
$$
rows of the block. Indeed each cut saturates a sum of individual
upper bounds and this argument works in **every run order**.

Project each block to its $\eta$ coordinates from §3, using
just its own retained rows. The chain spaces are a product.
For any pair of rows from distinct blocks the row in the
earlier block receives every run that the later row receives,
since whenever a run enters a later block it fills the earlier
one. Their difference of cumulative gains is therefore
monotone. Each physical neighbor inequality between blocks
holds throughout by the two original endpoints. Adjacent rows
within a block have unchanged inequalities when physically
adjacent. Projection always gives a partition even across a
gap because of the index shifts in $\eta$. Thus independent
block paths lift without any compatibility checks.

Let $x_s,y_s$ be these projected paths and $U_s$ the physical
exchange restricted to the block, including its full and empty
runs. In the signed convention of (2) we have
$$
               U_{y,x}=\prod_s (U_s)_{y_s,x_s}.                 \tag{3}
$$
To see this, take one adjacent crossing of lengths $h,k$.
If both lie in the same closed interval $[l_s,r_s]$, earlier
blocks are entirely full and later ones entirely empty in
this pair. Delete these rows by §3. Only block $s$ remains,
and each other block individually reduces to the identity.

If an equality cut separates $h\le k$, every row receiving the
shorter run also receives the longer run. Indeed the shorter
is supported before the cut and the longer fills that prefix.
Removing double and unused rows leaves an exchange against the
empty run. The same argument holds inside each block. The
cancellation in §3 makes all these deterministic moves positive.
Thus (3) holds for each generator, hence for the whole exchange
on the product of the block spaces.

**Circuit.** In each block delete zero runs, complement in its
entire $D_s$-row frame using (2), then delete the now-empty
former full runs. The reflection proof works without first
deleting any rows. In particular no extra phases accompany the
deletion of a length-zero run. For the resulting total length use
a public cap
$$
        d\ \ge\ \sum_s\sum_{j:\ l_s<h_j<r_s} (r_s-h_j).
$$
Each run can contribute in at most one block. Under the balanced
caps of §4, $d=p\max_s D_s$ is sufficient. All incidence tables
for (3) and (2) together use $O(p\sum_s D_s)=O(b)$ slots.
The cuts, lengths and endpoint controls
survive the exchange, and all intermediate path encodings are
replaced reversibly before acting.

Call the shortened ordinary actions of §4 on the blocks in
decreasing order of their remaining lengths, with rank $i$
assigned capacity $\lfloor d/i\rfloor$ for up to $O(\sqrt b)$
blocks. A single sort routes the compressed paths to these
slots. All ambient areas are $O(b)$, even with index gaps.
The action costs sum to $\widetilde O(b^{1/4}d^{5/4})$ by
$\sum i^{-5/4}<\infty$. Conversions as in §4 and all routing
fit $\widetilde O(b+b^{1/4}d^{5/4})$, including $O(\sqrt b)$
endpoint records per block. This proves the stated bound with
coherent cuts. If $d=0$ only deterministic changes remain.

**Example.** For even $K$ take $K$ rows and two lists, each
of lengths $K-1,K-3,\ldots,1$. Set $\kappa_i=K-i$ and
$c_{2j-1}=c_{2j}=K-2j+1$. The panel has $b=K^2/2$ cells.
No row is full or unused. Every even cut is saturated and
every odd cut has slack one. Within a pair of rows the two
active runs each gain one cell. Either allocation order is
legal since the initial gap is one. The space has dimension
$2^{K/2}$ and the exchange acts on every pair, with $d=K$.
The complete signed exchange including all signs costs
$\widetilde O(b)$. Both lists have valid column-seed lengths
of the same partition. The circuit covers the entire signed
space without requiring that a particular carrier was saved.

## 7. A mixed row cut without any change of seeds

Take V lengths $h_i$ and H lengths $k_j$ in a balanced frame,
with $O(\sqrt b)$ runs on either side. For any $a$ rows $A$
we have
$$
 \sum_{i\in A}(\mu_i-\kappa_i)
      \le \sum_i\min(a,h_i)+\sum_j k_j.
$$
Suppose equality holds. Then all H runs lie entirely in $A$
and every V run of length at least $a$ fills $A$. Each shorter
V run is contained in $A$. This holds throughout the mixed
grid since all the run totals and external endpoints are
unchanged. A saturated cut, if any, is found from the largest
row counts.

**Each long V run crosses every H run deterministically with
sign $+1$.** At such a cell every nonempty row of the ribbon
contains a V box. Write $c$ for the number of components and
$q$ for the number of upward steps. Then $h=c+q$ and all $c$
optional endpoints are selected. The determinant in the
[ribbon formula](../induction/two-dimensional.md#5-exchanging-two-adjacent-signed-runs)
is the full positive determinant of the square interlacing
matrix, hence one. The remaining sign exponent is
$$
 \binom h2-\binom c2+\binom{q+1}2+(c-1)q,
$$
which is even. Indeed a step start is less than its own end
and the ends of all subsequent upward steps. The other two
comparison counts together count each upward step against
each other component once. The V run retains its row set,
and the H run is simply translated by one column.

Record the long V selections outside $A$ as spectators. On
$A$ use the index shifts of §3, subtracting also the number
of long V runs already passed from every current row length.
This deletes the long V runs and preserves all relative
contents in any remaining mixed pair. The projection gives
legal H strips since the horizontal interlacing inequalities
across retained rows can only weaken when gaps are removed
with the index shifts. For the inverse, each row in $A$ gains
at every step where any row outside $A$ gains. Hence all
neighbor inequalities across the cut hold by monotonicity of
the relative gains and the two endpoints. During an H step the
outside rows are fixed, so these same inequalities ensure
horizontal interlacing across the cut. All spectator rows can
therefore be restored without an additional projection.

Apply just the remaining mixed grid. If at most $p_0$ short V
runs remain, its charge is $\widetilde O(b+bp_0)$ since
one V run crosses $O(\sqrt b)$ H runs at $O(\sqrt b)$
records apiece. The charge includes the two incidence table
changes by sorted scans. In particular if all V runs fill
$A$ the entire stable exchange in signed coordinates is
quasilinear. More generally the reduced grid has at most
$\sum_i(a-h_i)_+$ V holes, so §5 also applies with that
public cap. This directly addresses the H/V crossings of the
band schedule whenever the local promise holds.

The [small-size tests](../../../tests/test_ribbon_fuse.py)
check the full rectangle and every prefix and suffix padding
length in several shapes. They also compare the hole exchange
with ordinary skew generator products including signs, zero
lengths and interior discarded rows. The arbitrary-chunk check
extracts, exchanges and restores each carrier of three ordinary
letters, comparing the sum with the full physical exchange. The
cut checks include interleaved physical rows and the $K=4$
instance of the half-filled family. Mixed cases check both full
and partial reductions by §7.

## 8. Using the bounded-side action

Assume both physical sides are $O(\sqrt b)$ throughout this section.
With the [bounded-side circuit](boxed.md#2-controlled-action-with-no-loss-of-the-frame-constraint)
the following stronger costs apply to the same transformations.

| Operation | Gate bound up to logarithms |
| --- | --- |
| §2 reversal in a rectangle missing at most $t$ cells | $b+b\min(t,b^{1/6}t^{1/3})$ |
| §4 V/V exchange with one shortened side of length at most $u$ | $b+b\min(u,b^{1/6}u^{1/3})$ |
| §§4, 6 V/V exchange with total shortened length at most $d$ | $b+\min(d^2,b^{1/6}d^{4/3})$ |
| §7 H/V after deleting long V runs, at most $u$ holes left | $b+\min(bu,b^{5/4}u^{1/4})$ |

For the first row, replace the extra row-one padding of §2 by
upper-right square padding just once. The real rectangle is
translated by a common shift, so its reversal still uses (1).
On the second row the shortened chains fit in an $O(\sqrt b)$
square by the content shifts of §3. For either row let $v$ be
the positive length cap $t$ or $u$. There are $O(1+b/v)$ windows
of width at most $2v$, each now costing
$\widetilde O(\min(v^2,b^{1/6}v^{4/3}))$. All conversions together
cost $\widetilde O(b)$ by [fast strip preparation](../induction/strip-fast.md).
Use the deterministic map at $v=0$.

For the third row use the same action once, or at all the
harmonic capacities $d/i$ in §6. Both exponents $2$ and $4/3$
give convergent rank sums. The last row uses the
[dense-list exchange](single-hole.md) in the remaining frame.
The mixed H list may be expanded at the interface. This accounts
for the extra changes of carrier in that result.

For example the two rectangular carriers in §4 have $u\le K$
at $b=\Theta(K^2)$. The second row then gives
$\widetilde O(K^{8/3})$ in place of $\widetilde O(K^{11/4})$.
