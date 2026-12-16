# Balanced-hook coupling with a small residual diagram and spin actions on skew intervals

15 December 2026. The direct straight-carrier results are in
[§6](#6-a-direct-balanced-hook-circuit-for-straight-carriers)
and [§7](#7-keep-an-arbitrary-smaller-carrier-intact). If $R$
boxes remain outside a fixed number of rows and columns, coupling
an arbitrary vector with the balanced hook costs
$\widetilde O(n\sqrt{R+1})$ gates for $0\le R\le n$.
This uses the proposed full-transform bound only on the smaller
diagram. Improving the exponent for unrestricted shapes remains open.

The first five sections give independent skew estimates.
Let an interval consist of $b$ skew cells. In the
operator result they are incomparable, so all $b!$ orders are
legal. The mean square result allows comparable cells. Allow
coherent cell sets and an ambient
coordinate cap $N$. Write $g$ for a lower bound on the absolute
difference of distinct contents. Use $D$ for the ordinary skew Young
action. In the shifted case use the linear action
$$
             D(s_i)=T_i\otimes\overline{v_i},
$$
where $T_i$ is the [shifted seminormal generator](mixed-spin.md#2-a-prefix-compatible-shifted-convention)
and $v_i=(\Gamma_{i+1}-\Gamma_i)/\sqrt2$ is the bare spin lift in
a second register. The projective signs cancel in this tensor product.

Here are two bounds for a controlled permutation, with different
error guarantees. Tildes hide powers of $\log(2N/\epsilon)$.

* For an antichain with any fixed $g>4$, put $\lambda=1-4/g$. The clean operator
  error bound is $\widetilde O_g(b^{2-\lambda/4})$ gates. This
  includes the doubled shifted action. On a **fixed** permutation
  the second lift can be removed, giving the projective action with
  prescribed word sign at the same cost.
* For **any** skew interval let $M$ bound the sizes of all principal
  ideals and filters, counting the pivot cell. The clean root mean
  square error over a complete basis costs
  $\widetilde O(b^{3/2}\sqrt M)$ gates. This gives
  $\widetilde O(b^{3/2})$ on every antichain including gap two,
  and on intervals of bounded row and column lengths. Equivalently
  this is a vector bound on a purification of the maximally mixed
  interval. It holds for each requested permutation separately.

The [collective spin approach](../routing/square-batch.md) gives a stronger
ordinary operator estimate. The randomization here works directly
on shifted cells as well, with no signed-strip simulation. Section 5
gives the application to the balanced hook and the exact limit of
the mean square statement. None of these estimates gives a faster
unrestricted Young QFT.

## 1. A bound on the first packet after a group average

Let $\rho$ be any density matrix invariant under the action on $r$
consecutive positions. Restrict to a fixed set of cells there and
condition on classical cell data outside the positions. The
invariance persists, since these controls commute with the action.
Spectators can be arbitrary. Let $p(w)$ be the resulting word
probability, tracing out all the spin and spectator registers.

For an adjacent exchange of cells $x,y$, written by content, put
$a=1/|x-y|$ in the ordinary case. In the shifted case put
$$
 a^2=\frac{q_x+q_y}{(q_y-q_x)^2}
 =\frac1{(x-y)^2}\left(1+\frac{(x-y)^2-1}{(x+y+1)^2}\right),
 \qquad q_x=x(x+1)/2 .
$$
In either case
$$
               p(w)\le\frac{1+a}{1-a}\,p(s_i w).              \tag{1}
$$
Indeed the sum of the two word subspaces is invariant under the
Hermitian involution $D(s_i)$. The compression of either of its
two spectral projectors to the first word lies between
$(1-a)I/2$ and $(1+a)I/2$, by the diagonal block of the generator.
Equivalently on either eigenspace the probability of the first
word is at most $(1+a)/2$ by the norm of a product of projections.
The commuting density is a mixture of the two eigenspaces within
this pair. This proof includes off-diagonal coherences.

Moving one cell past any subset of the others, each at most once,
costs a probability ratio at most $C_g r^{4/g}$. For ordinary cells
sum $\log((1+a)/(1-a))=2a+O_g(a^2)$ on the two sides of the moving
cell, using distances at least $jg$ on each side. For shifted cells
the same exponent holds. Order the cells on either side by distance
$d$. For $d\le x+1$, the excess of $a$ over $1/d$ is at most
$d/(2(x+1)^2)$, summing to $O(1)$. Put
$u=\min(r,1+\lfloor(x+1)/g\rfloor)$. The sum on each side in
this range is at most $g^{-1}\log u+O_g(1)$. More distant cells
occur only on the right. Their sum is bounded by
$(\sqrt2/g)\log(r/u)+O_g(1)$, using successive distances
at least $x+1+(j-1)g$ and at least $jg$. Thus the total is at
most $(2/g)\log r+O_g(1)$, and the squares sum to a constant.

Fix $h$ specified cells. Conditional on both their relative order
and the complementary relative order, move them from any $h$ slots
to any other $h$ slots by a stable shuffle. Each marked cell passes
each unmarked cell at most once. Comparing the possible slot sets
by (1) gives
$$
 \Pr[\text{all marked cells in the first } t]
 \le (C_g r^{4/g})^h\frac{\binom th}{\binom rh}
 \le (C_g t/r^\lambda)^h.                                    \tag{2}
$$
Averaging restores the same bound without the conditioning.

## 2. One sparse side of a packet exchange suffices

Consider a stable exchange of $A,B$, with at most $t$ cells each.
Think of the letters as original wires on the two sides. Partition
the union of the actual cells by cutting its sorted contents at
every gap at least $R=128t^2$. The intergroup parameter
$W=\sum_{i<j}m_i m_j/(L_j-U_i)$, in the notation of the
[terminal exchange circuit](terminal-exchange.md), is at most
$2t^2/R$. Call an input good when each group contains at most $h$
cells from $B$. There is **no cap** on the number from $A$.
There is a clean circuit correct on the good input subspace using
$\widetilde O(t(h+1))$ gates.

Here are the changes to the terminal exchange proof. Use the
left-insertion word moving each original $B$ wire through $A$.
In a degree-$l$ history of the matched selectors there, original
wire tags are constant except for a transposition at each diagonal
correction. During any intervening induced stretch each tag has at
most $h+l$ original $B$ wires. Restricting the insertion word to
a tag of total size $m$ leaves at most $h+l$ mobile wires, each
moving by one adjacent sweep of length at most $m$. The same holds
for partial sweeps at the ends of the stretch. Compute the list of
mobile wires by stable compaction. At each stage the sorted list
of unprocessed predecessors supplies the original crossing times
at all adjacent positions as in
[the terminal sweep controls](terminal-exchange.md#6-shifted-terminal-exchange-and-the-pin-sign).
Allocate $O(t/u)$ slots of capacity $u$ for tags with
$u/2<m\le u$ at each dyadic $u$, including singletons. The cost
is $\widetilde O(t(h+l))$ for the stretch. No lookup per crossing
is needed. These controls depend on tags and the selected times,
independently of the interior Young rotations.

For the shifted case remove the two bare lifts in the interaction
picture. Only the first spin register participates in the resulting
even Clifford products, exactly as in the terminal exchange proof.
The two final bare lifts together cost $\widetilde O(t)$ even with
variable packet lengths. Sort the axis destinations with a fixed sorting network
and apply the paired transposition lift at each active comparator.
The lift of a transposition of axes $a,b$ is
$(\Gamma_b-\Gamma_a)/\sqrt2$. Its two-factor version is
independent of the sign of the chosen word, since each factor
changes by the same sign. Hence the paired sorting network gives
the exact paired lift. No sign computation on variable lengths
is needed. Use the same routing to group the axes in a stretch
and undo it afterward. The internal even Clifford products
are insensitive to the common sign on permuted axes.

Include the diagonal input projection $P$ onto good words in the
success block by a reversible predicate with a rejection flag.
In particular it is unnecessary to recover the original good
predicate from the rotated output. The degree-$l$ block is
$2^l M_lP$ with the notation of the terminal proof. Invalid histories
are rejected. On all successful histories starting in $P$ the
shortened sweeps have identical amplitudes and inverse selector
codes to the full circuit. The compressed truncation therefore
approximates $D(\pi)P/2$ in operator norm, since the unshortened
series has a geometric tail. The cubic amplification polynomial
$3X-4XX^\dagger X$ takes that partial isometry divided by two
to $D(\pi)P$. This proves the clean vector bound on good inputs
with logarithmic degree, while on the complement the vector error
is at most two by unitarity. No measurement of the good predicate
occurs.

## 3. Coherent uniform permutations give worst-case permutations

For $D$ linear, let $U_s$ be a unitary circuit controlled by a
uniform permutation $s$ of the interval. The guarantee we seek is
$$
 \sup_{\|v\|=1}
 \left(\mathbb E_s
 \|U_s|v,0\rangle-|D(s)v,0\rangle\|^2\right)^{1/2}\le\xi.     \tag{3}
$$
The supremum includes references. Prepare uniform $s$, run $U_s$
then $U_{s\pi^{-1}}^\dagger$, and erase the uniform permutation.
The ideal identity is $D(s\pi^{-1})^\dagger D(s)=D(\pi)$.
The first error is at most $\xi$. For the adjoint, multiply the
difference by $U_{s\pi^{-1}}$ and apply (3) to the fixed vector
$D(\pi)v$ with the fresh uniform variable $s\pi^{-1}$. This costs
another $\xi$. The estimate holds for each $\pi$ and hence for a
control in superposition by orthogonality. All permutation products,
uniform permutation preparations and their inverses cost
$\widetilde O(b)$ by reversible sorting and the usual uniform
permutation circuits. Only the *analysis* averages the controls.

### A schedule whose prefixes have the required invariance

Factor a uniform permutation by splitting its input positions in
halves. Apply independent uniform permutations within the halves,
then a uniform stable shuffle. This is a bijective encoding,
computed recursively from the destination ranks by stable sorting.
To merge the two resulting lists, call them $A,B$ and split the
target output in halves. Its first half needs $A_1,B_1$ and its
second half needs $A_2,B_2$, all in order. Exchange the contiguous
blocks $A_2,B_1$ and recurse into the two output halves. All
interval lengths in both recursions have public capacities.
Compute the lengths of these four pieces from the persistent
shuffle masks, using one scan per level.

For each such block exchange use the following schedule. Let $L$
be the next power of two above or equal to the enclosing merge
length. Pad both sides to capacity $L$ with *empty slots*, placing
the right side flush right. Blanks carry no representation.
For a dyadic capacity $m$ on the right define
$$
             t_m=\max(1,2^{\lfloor(\lambda/4)\log_2 m-C\rfloor})
$$
with $C$ a sufficiently large fixed constant. At the root take
$m=L$. Split the left side into packets of capacity $t_m$.
Process these from right to left. Each packet crosses the first
$m/2$ right slots in successive packets of capacity $t_m$,
from left to right. It then crosses the **entire remaining right
half** by this same rule at $m/2$, subdividing the left packet into
packets of size $t_{m/2}$ before proceeding. Only after completing
this recursion does the next left packet begin. Stop at $m=1$.
The capacities divide their predecessors. At $t_m=1$ exact single
crossings are enough.

Just before each nonempty packet crossing at scale $m>1$, the
right packet starts a contiguous interval of at least $m/2$
live right cells in the physical order. These are positions of
the same original child of the uniform permutation split. Indeed
the current packet has yet to cross the last $m/2$ slots. If
it encounters a live right cell in the first half, the last
half is entirely live by right justification. Previously processed
left packets have passed the *whole* right list, and unprocessed
left packets are behind the current one. The recursive call
preserves this property on the remaining right suffix.

In the error estimate take the **ideal prefix** up to this
crossing. Fix the parent shuffle and earlier merge choices, and
average the independent uniform child permutations. At the start
of the shuffle the averaged data density commutes with the two
child groups. After any fixed ideal prefix it commutes with their
conjugates by the prefix position permutation. In particular it
commutes with the full symmetric group on the just identified
contiguous right interval. The left packet and all outside
cell records may be conditioned on in (2). The control registers
retain the sampled child permutations, but the bad-input test
only uses the current cell records and fixed shuffle data.
Consequently its squared norm on the coherent state is exactly
its probability in this averaged density. Child errors are
bounded separately by the same ideal-prefix hybrid.

For a crossing with right interval size $r\ge m/2$, take
$t=t_m$. A group with at least $h$ right packet cells fits them
in a content interval of length at most $2tR$, by construction
of the cuts. Conditional on the right cell set there are at most
$r$ choices of the leftmost such cell and at most
$(1+2tR)^{h-1}$ choices of companions. By (2) the bad probability
is bounded by
$$
              r\left(C'_g t^4/r^\lambda\right)^h .
$$
Choose $C$ so the parenthesis is at most $1/2$ whenever $t>1$.
Taking $h=O_g(\log(2N/\epsilon))$ makes the sum of twice the
square roots of all bad probabilities smaller than the desired
error budget. This uses only polynomially many crossings.
Give each good-subspace circuit an inverse-polynomial share
of $\epsilon$ as well. The hybrid proves (3) with clean work.
It does not require successful rejection flags at every step.

### Wiring and cost

Empty slots can be implemented by stable compaction of a public
pair of packets, applying the supported exchange, then filling
the known output slots. For a spin register allocate dummy axes
for blanks and route the live axes together with the records,
undoing the layout at the end of the enclosing exchange.
A layout change is a conjugation by paired sorting lifts. The
logical action in the changed layout uses the image axes in
their original order. Common signs cancel in the doubled
generators. Paired lifts form a genuine representation, so
the successive layout changes telescope exactly. A controlled
transposition of a public pair of axes costs polylogarithmically
many gates in the [partial parity encoding](spin-phase.md#3-endpoint-transport-and-a-shortcut-for-the-whole-volume).
These operations need only rotations of public Clifford axes and
products of two axes. The actual generators use only the live
axes after the layout is undone. All packet pairs
in the recursive schedule are public slots. There is no scan of
the whole merge array at each crossing.

At scale $m$ there are $L/t_m$ left packets over all invocations.
Each crosses at most $m/(2t_m)$ first-half packets at cost
$\widetilde O(t_m)$ each. Even an additional scan of all $m$
slots per left packet fits. Thus one block exchange costs
$$
        \widetilde O_g\left(L\sum_{m=1,2,4,\ldots,L} m/t_m\right)
        =\widetilde O_g(L^{2-\lambda/4}).
$$
In the merge recursion the lengths at a level sum to the root
length. The same is true in the outer permutation recursion.
This proves the first bound. For a specified projective word,
undo the bare second-register action with the sign fixed once
by the [Pin sign recursion](terminal-exchange.md#6-shifted-terminal-exchange-and-the-pin-sign).
The remaining shifted action has the prescribed sign. No choice
of projective section for a coherently varying permutation is
needed in the doubled construction.

## 4. A sharper bound with a maximally mixed interval

For a fixed permutation and the maximally mixed input, after
every ideal prefix all legal cell orders are still uniform. This
is true for both the ordinary and shifted actions. The result
uses a conditional probability estimate for random linear
extensions, so it permits comparable cells.

### Exposure in an arbitrary skew poset

For a uniform linear extension of a poset of size $r$, the chance
that the first cell belongs to a fixed upward-closed filter $U$
is at most $|U|/r$. To see this, fix the internal order on $U$
and on its complement. In a legal binary shuffle starting with
$U$, exchange the first membership bit with **any** complementary
bit, retaining the internal orders. The result stays legal since
only membership in $U$ moves later in the componentwise order.
Each such input has $r-|U|$ choices and each resulting shuffle
beginning outside $U$ has at most $|U|$ preimages. This proves
the bound, including after averaging the two orders. The last
cell has the dual bound with a downward-closed ideal.

Cells of any one content are totally ordered in either skew
diagram. Indeed for two such cells, moving right from the upper
one to the column of the lower one and then down gives a path
in the skew diagram. Thus all remaining cells of a specified
content lie in the filter of the first such cell and the ideal
of the last. Both sets have size at most $M$, a property
inherited by every subinterval. If row and column lengths are
bounded by $K$, take $M\le K^2$. Every successor of a pivot is
in a column reached along the pivot row, and there are at most
$K$ cells per such column. Reverse the roles of rows and columns
for predecessors.

Use the stable merges of §3 to factor a requested permutation,
without the uniform outer control. At a block exchange of capacity
$L$ use packets of capacity $t$ throughout. The two live packets
form a contiguous interval of at most $2t$ positions inside a
merge of length at least $L/2$. Given the enclosing cell set and
the outside data, its legal orders are uniform. Expose the pair
from whichever end of the enclosing merge costs fewer earlier
positions, first revealing all intervening letters. In reverse
order use the dual ideal bound. During exposure of the pair the
remaining length is at least $L/8$ for $t\le L/16$. At each
step, even conditional on every previous exposure, any specified
content has probability at most $8M/L$.

Take $H$ a sufficiently large constant times $\log(2N/\epsilon)$
and set
$$
      R=\lceil H^6\rceil,\qquad
      t=\max(1,\lfloor\sqrt{L/M}/H^5\rfloor).
$$
Use the same sorted gap partition at $R$. If $t=1$ use direct
gates. Otherwise use the original small-group circuit with input
projection on $\max m_i\le H$ and $W_{\rm dyad}\le1/16$.
Here $W_{\rm dyad}$ rounds each gap denominator down to a power
of two, so $W\le W_{\rm dyad}\le 2W$. It is computed exactly by
the dyadic prefix counts in the [selector construction](terminal-exchange.md#3-matched-forward-and-reverse-choices).
Round $H$ up to an integer.

A chain of $H$ successive sampled gaps below $R$ forces $H$
sampled positions to have contents within $HR$ of the earliest
exposed one. For any specified such positions the conditional
bound gives probability at most $[8M(2HR+1)/L]^{H-1}$.
Taking the union over at most $(2t)^H$ choices gives at most
$2t[16tM(2HR+1)/L]^{H-1}$. For $t>1$ we have
$L/M\ge4H^{10}$, so this is at most $2t\,2^{1-H}$ for
sufficiently large $H$. On its complement each half-open interval of
length $R$ contains at most $H$ samples. Moreover
$$
      W\le H^2 S,\qquad
      S=\sum_{x<y\text{ sampled},\ y-x\ge R}\frac1{y-x}.
$$
Indeed each pair of clusters is represented by its nearest two
endpoints, a different sample pair for every cluster pair.

Expose the sample sequentially and stop accumulating increments
of $S$ once the past sample violates the occupancy cap. Before
stopping, an increment $Z$ is at most
$B=O(H\log(2L)/R)$ by summing successive intervals of length $R$
on both sides of the arriving cell, starting one interval away.
Only $2t$ occupied intervals are needed even with arbitrarily large
coordinates. Its conditional expectation is $O(t M\log(2L)/L)$,
since any specified content has probability at most $8M/L$
and the harmonic sum over distinct possible contents around each
previous sample is $O(\log(2L))$.
Both bounds continue to hold for stopped increments set to zero.
The inequality $e^{z/B}\le1+(e-1)z/B$ for $0\le z\le B$ gives
$$
 \Pr\left[\sum Z>1/(32H^2)\right]
 \le\exp\left(\frac{O(t^2 M\log(2L)/L)-1/(32H^2)}{B}\right)
 \le e^{-\Omega(H^2)} .
$$
On the no-chain event the stopped sum is the actual sum. Thus the
bad-subspace probability is small enough for the same clean-vector
hybrid as in §3, this time on a purification of the mixed state.
The charge per block exchange is $\widetilde O(L^2/t)$, including
the case $t=1$ since then $\sqrt{L/M}<2H^5$. Summing both recursions
proves the second bound.

## 5. Balanced hook and spin consequences

For even $b$ take $k=b/2$ and $B_k(s)=\bigwedge^k P_s$ on the
point modes. The known signed permutation costs
$\widetilde O(b)$ by routing and occupied inversion parity. The
[one-hook conversion](../reductions/phase-branches.md#2-coupling-an-exterior-register-with-just-one-hook-oracle)
puts the balanced hook $(k+1,1^{k-1})$ inside this exterior action
by occupying the constant mode. The controlled permutation bound
therefore gives a one-sided extractor on $D\otimes B_k$ at cost
$$
             \widetilde O_g(b^{2-\lambda/4})+F(b).
$$
Here $F(b)$ is one full real Young Fourier call of size $b$.
Precisely, prepare uniform $s$, apply $D(s)\otimes B_k(s)$ and
then Fourier transform the group register. For an isometric copy
$J$ of shape $\nu$ the result on $J|j\rangle$ is
$d_\nu^{-1/2}\sum_i |\nu,i,j\rangle J|i\rangle$ by
[the extraction identity](../routing/band-grid.md#1-why-complete-rows-are-useful).
This uses arbitrary input on the skew interval at gap $g>4$.
For any skew interval the same construction costs
$\widetilde O(b^{3/2}\sqrt M)+F(b)$ **if the reduced input on the
$D$ register is maximally mixed**, including arbitrary
purifications. The controlled exterior action does not change
that reduced state for a fixed $s$. For either error promise
the adjoint has the same bound on the corresponding ideal outputs.
The [three-halves proposal](../routing/three-halves.md) gives
$F(b)=\widetilde O(b^{3/2})$ under its circuit assumptions.

On a staircase suffix of separated incomparable corners the
operator estimate also gives the terminal exchanges in the
[Clifford mask recursion](spin-phase.md#5-a-reduction-to-fixed-terminal-exchanges).
Every child cell set inherits the gap, so the costs sum
geometrically, plus the one-time sparse frame setup. The
mixed-state estimate cannot be substituted into an arbitrary
recursive spin computation without verifying the marginal at
each call. Nor is the skew carrier an arbitrary straight Young
carrier. Every full straight diagram of size at least two has
comparable cells. This is the remaining distinction for the
[unrestricted balanced-hook reduction](../reductions/phase-branches.md).

The [finite checks](../../../tests/test_hook_batch.py) exercise twirling
with coherences in both representations, the randomization
identity, amplification with a noncommuting input projection,
the padded dyadic crossing schedule and the conditional content
bound on skew diagrams with repeated contents. They check exact
finite identities and layouts. There is no end-to-end compiler
or finite-size crossover estimate here.

## 6. A direct balanced-hook circuit for straight carriers

This separate argument applies to **all vectors** in the stated
straight carriers, independent of the twirling argument. It gives
an improved bound when a few rows or columns carry most of the
mass, even if the Durfee square grows. It uses no Fourier oracle.

For $\lambda\vdash n$ of Durfee side $d$, form the $2d$ lengths
$$
       \lambda_1,\ldots,\lambda_d,\quad
       \lambda'_1-d,\ldots,\lambda'_d-d .
$$
Denote them in decreasing order by $w_1,\ldots,w_{2d}$ and set
$A(\lambda)=\sum_i i w_i$. On coherent inputs with $d\le D$ and
$A(\lambda)\le A$ the one-sided Kronecker transform of
$[\lambda]$ with **any hook**, including the balanced hook, costs
$$
                     \boxed{\widetilde O(D A)} .               \tag{4}
$$
This includes the adjoint on the image and any reference. One may
take $D\le\sqrt n$ and $A\le 2Dn$. In particular the cost is
quasilinear for polylogarithmic Durfee side. For
$\lambda=(n-d(d-1),d^{d-1})$ with $n\ge d^2$, one has
$A(\lambda)=n+O(d^3)$, giving $\widetilde O(nd+d^4)$.
This is below exponent $3/2$ when $d\le n^{3/8-\eta}$ for fixed
$\eta>0$. A square still costs order $n^2$ in this construction.

### Put the short strips first

In the [signed word transform](../growth/hook-recursion.md#1-the-signed-word-transform)
assign a positive symbol to each top row and a negative symbol
to each lower column listed above. Pad with zero lengths up to
$2D$ symbols. Order the symbols by **increasing** length, with
any fixed tie rule. There is an explicit chain $C_\lambda$ in
this order. At each prefix, write the selected positive lengths
in decreasing order above the diagram whose column lengths are
the selected negative lengths in decreasing order. Ignore zero
lengths. This is a partition because every nonzero top length
is at least $d$ and the lower width is at most $d$. Inserting a
positive row of length $l$ increases each of the first $l$
column heights by one, a horizontal strip. Inserting a lower
column increases the first rows of the lower diagram by one,
a vertical strip. The final shape is exactly $\lambda$.

For the sign list $s$, apply the inverse word transform
$W_s^\dagger|C_\lambda,P\rangle$ to embed the entire carrier.
The chosen chain defines the copy and its phase. No standard
tableau for the image seed is required. Keep the input shape
label to determine all ordering controls. The chain endpoints
can be computed in $\widetilde O(n+D^2)$ gates using sorted
lists of at most $2D$ lengths at each prefix, storing compact
equal-row intervals for the tall lower part.

For $j=1,\ldots,2D$ let $m_j$ be the accumulated length through
the $j$th letter. Its public cap can be taken to be
$$
        M_j=\min(n,\lfloor A/(2D-j+1)\rfloor),
$$
since every already included weight has decreasing rank at least
$2D-j+1$, with zero padding placed last in decreasing order.
In particular $\sum_j M_j=O(A\log(2D))$. Use a prefix buffer
of this capacity at stage $j$. The signed Pieri stream costs
$\widetilde O(D)$ per position, since every prefix uses at most
$2D$ signed strips. To encode the subset data, start at the last
stage and compact the earlier symbols into the next smaller
buffer, reversing the operations for decoding. Buffer capacities
and stage counts are public even on superpositions of shapes.
Every scan, including reversible mask conversion and the
adjacent boundary updates, fits the sum of the caps. This gives
$\widetilde O(D A)$ for the embedding or its inverse. It also
gives this cost for a controlled ordinary permutation on
$[\lambda]$, by acting on the embedded word and decoding.

### Pair the word with the exterior mask

Use the [hook mode conversion](../reductions/phase-branches.md#2-coupling-an-exterior-register-with-just-one-hook-oracle)
to put the hook $(n-r,1^r)$ in $\bigwedge^r\mathbb C^n$ with
the constant mode unoccupied. This is a binary word $z$ with
a positive zero and a negative one. For the first word $y$,
replace the two symbols at each site by the pair $(y_i,z_i)$,
ordered by the first symbol and then the bit. Its sign is
$s_{y_i}(-1)^{z_i}$. Include the diagonal phase $(-1)^f$ with
$$
 f=\sum_{i<j}
   \left([y_i=y_j,\ s_{y_i}=-1,\ z_i>z_j]
     +[z_i=z_j=1,\ y_i>y_j]\right).
$$
An adjacent swap changes the phase exactly when distinct pairs
would incur an equal-negative-letter sign in one of the two
inputs. Identical pairs already have the product sign.
Thus this map intertwines the two input actions with the paired
word action, generator by generator. This extends the
[binary product sign argument](../reductions/point-hook.md#3-why-a-single-large-hook-cannot-finish-the-phase)
to a shape-dependent alphabet. Both counts cost
$\widetilde O(n)$ by stable grouping and reversible inversion
counts. The local pairing itself is bijective.

Apply the signed transform to the $4D$ paired symbols. Each of the two
stages belonging to the $j$th original letter has active
length at most $M_j$, independent of how the two bit values
split the original letter. The same gate bound follows. All
signs, histogram lengths and partial chains are processed
coherently. The output ordinary tableau carries the diagonal
action. By Schur's lemma the remaining registers encode an
isometry on each multiplicity space independent of the tableau
index. In particular the output need not enumerate the
Kronecker copies. Reversing the circuit on the image restores
the input and all scratch. The three component transforms and
the reversible phase each use an inverse-polynomial share of the
clean error, preserving the logarithmic precision dependence.

More generally, embedding a second straight shape of Durfee side
at most $E$ by the same method gives a $4DE$-letter alphabet.
For two negative symbol classes use the first inversion count
for each negative class on the first side and the second count
for each negative class on the second side. Each of the $2E$
stages per first letter fits $M_j$. Using either alphabet as
the primary one yields a bound of
$\widetilde O(\min(D E^2 A_1,E D^2 A_2))$ for public profile caps
$A_1,A_2$, including the original embeddings. The balanced-hook
claim avoids needing any growth estimate for the second alphabet.

## 7. Keep an arbitrary smaller carrier intact

There is a stronger straight-carrier estimate when a few rows
and columns cover most boxes. Fix public $a,b\ge0$ and write
$k=a+b$. Suppose at most $R$ boxes of $\lambda$ lie outside
the union of the first $a$ rows and first $b$ columns. For
$k=O(1)$ the one-sided balanced-hook coupling has cost
$$
 \boxed{\widetilde O\left(n\sqrt{R+1}\right)} .                \tag{5}
$$
Use the [size-controlled QFT and action](../routing/three-halves.md)
only at capacity $R$. The core is a straight diagram, so the
action can take ambient cap $2R$ and both calls together cost
$\widetilde O((R+1)^{3/2})$. This fits (5) for $R\le n$.
It works on arbitrary inputs and coherent shapes under the public
promise, with an adjoint on the image. It actually covers any
exterior degree and hence any hook. For $R\le n^{1-\delta}$,
$0<\delta<1$, the bound gives exponent
$3/2-\delta/2$. The bound is quasilinear at polylogarithmic
$R$. In the long first row example of §6 one can take $R=d(d-1)$,
so (5) beats $3/2$ throughout $d\le n^{1/2-\delta}$ with fixed
$\delta>0$.

### A word with one internal carrier

Use the partition $\gamma_i=(\lambda_{a+i}-b)_+$, of size
$r\le R$. Start the signed Pieri chain at $\gamma$. Insert the
positive lengths $(\lambda_i-b)_+$ for $i=a,\ldots,1$, as
successive top rows. Each is at least the previous top width
unless zero and empty. This gives the partition left after
deleting the first $b$ columns of $\lambda$. Now insert the
negative lengths $\lambda'_j$ for $j=b,\ldots,1$ as successive
left columns. Each step has the required strip type, including
empty steps. The endpoint is $\lambda$.

Use a word on symbols $0,1,\ldots,k$ of the prescribed histogram,
with a separate tableau of shape $\gamma$ on the $r$ occurrences
of zero. The position action permutes the word. For each equal
nonzero symbol it takes the prescribed character of the induced
reordering. On the zero positions it acts by the Young matrix
of their induced reordering in occurrence ranks. This is the
induced representation with subgroup factors $[\gamma]$ and
the $k$ one-dimensional characters. In particular an adjacent
swap of zeros acts on adjacent ranks in the extra tableau.

There is a unitary from this word and tableau to a signed chain
starting at $\gamma$, with an ordinary tableau at its endpoint.
Indeed, retain the zeros and successively merge each new letter
by its subset of positions amongst the letters already merged
and the new ones. The [signed Pieri stream](../induction/batched-induction.md#2-a-signed-strip-of-arbitrary-size)
is precisely the induction intertwiner for each such inclusion.
The stable occurrence ranks compose under these merges. By
transitivity of induction their product intertwines the indicated
word action. One can also verify this inductively on adjacent
generators. An old-old adjacent swap acts on the corresponding
two old ranks, a new-new swap gives the prescribed sign, and a
mixed swap changes just the subset. Each is the subgroup action
in the stable coset convention of that stream. Retain the
intermediate shapes to distinguish repeated paths. Inverting
this transform on the explicit chain above embeds
$[\lambda]$ with a fixed copy convention.

### Couple the mask only on its zero-symbol positions

Attach an exterior mask, in point coordinates. Let $y$ be the
word just constructed and $z$ the mask. Use the phase of §6
with $s_0=+1$, including comparisons with symbol zero in the
second count. At each nonzero symbol replace it by the pair
$(y_i,z_i)$, of sign $s_{y_i}(-1)^{z_i}$. At the zeros extract
the bits of $z$ in their occurrence order into an $r$-bit mask,
retaining a single zero at each such site in the paired word.

The adjacent-swap proof of §6 applies to all pairs except two
zeros. On two adjacent zeros the comparison phase does not
change. The local action is exactly the tensor product of the
old core Young generator and the signed permutation on the
corresponding two core mask bits. Thus the new word model
has core
$$
             [\gamma]\otimes\bigwedge^{q}\mathbb C^r ,
             \qquad q=\#\{i:y_i=0,\ z_i=1\},
$$
with $2k$ ordinary signed symbols outside. Compute and retain
their histogram and $q$ as copy labels. These are invariant
under the position action.

Apply a one-sided extraction **only to this core**, using a
uniform permutation of the $r$ sites, controlled action on
$[\gamma]$, signed permutation of the mask and $F_r$ as in §5.
It produces a core shape $\nu$ and an ordinary tableau in that
shape, with the other registers opaque copy data. The procedure
works on a superposition of $q$ and on entanglement with the
rest of the word. Keep this copy data untouched. Use the
preceding signed word transform starting from $\nu$, now with
the $2k$ paired letters. It outputs the standard tableau of the
full diagonal action. The composition intertwines each adjacent
generator on the original tensor product, so Schur's lemma
gives a common isometry on the copies within every output
irrep. Neither an LR transform nor identification of the core
copies is required. Inverting on the image clears the paired
words, core controls and the original chain. Keep the original
$\lambda$ as an external copy label throughout.

### Public caps and total cost

For any partition reached from a size-$r$ starting shape by $u$
horizontal and $v$ vertical strips, deleting its first $u$ rows
and $v$ columns leaves at most $r$ boxes. For a horizontal strip
$\beta/\alpha$, $\beta_{i+1}\le\alpha_i$, and for a vertical
one $\beta_i\le\alpha_i+1$. Induction gives the claim. It is
inherited by **every ordinary tableau prefix** inside that
endpoint. The number of distinct positive row lengths of such
a prefix is at most
$$
                  u+v+\lfloor\sqrt{2R}\rfloor .
$$
The first $u$ rows and the lengths at most $v$ contribute at
most $u+v$. The remaining distinct lengths after subtraction
of $v$ cost at least their triangular number in the residual
diagram. This establishes the boundary cap even on branches
of the paired-word transform with arbitrary $\nu$.

Each forward or inverse word transform therefore uses
$\widetilde O(n k(k+\sqrt{R+1}))$ gates, allowing also growing
$k\ge1$. Take public buffers of length $n$ for each stage
and $O(k+\sqrt{R+1})$ equal-row records per boundary. The local
Pieri update, including its exterior transform, is quasilinear
in this boundary length. All stable subset conversions, histogram
arithmetic, chain construction and inversion counts fit the same
charge. Use the direct sums at cap $R$ for the one core extraction.
The case $r=0$ needs no core call. At $k=0$ use the core extraction
alone. Give the transforms inverse-polynomial shares of the
overall vector tolerance and use their clean adjoints on the
ideal images. For fixed $k$ this yields (5). If $R$ is linear
in $n$, the core alone can be as hard as the unrestricted
problem and no smaller exponent follows.

### Two small residual diagrams

The same argument extends to two straight inputs with fixed
row and column caps and residual sizes bounded by $R_1,R_2$.
Embed both as words with internal carriers. Give both zero symbols
positive sign for the inversion calculation of §6. Apply that
calculation to all letters, and mark as internal every position
where **either** symbol is zero. There are at most $R_1+R_2$
such positions. Each outside pair carries its product sign.
Across the boundary no pair of symbols can be identical, so
the comparison phase cancels all character signs there.
Neither zero subsequence changes its internal order at a boundary
swap.

On the internal positions a permutation acts by routing pairs,
the equal-pair product signs and the two original Young actions
on their respective zero subsequences. This follows on adjacent
generators, including a swap of two double zeros where both
Young actions apply. Compute the subsequence permutations by
stable occurrence ranks and erase them from the inverse routing.
Thus a single extraction at cap $R_1+R_2$ uses two smaller
controlled actions and one Fourier call. Merge the constant
number of outside pair symbols as before. Equation (5) holds
with $R=R_1+R_2$ under these fixed caps.

The [straight-carrier checks](../../../tests/test_hook_batch.py) verify
isometry and all adjacent intertwinings for small paired words,
test mixed signed induction with a nonscalar core of shape
$(2,1)$ and enumerate phase comparisons with interleaved zero
symbols. The two-residual extension follows algebraically from
the same generator rules.
