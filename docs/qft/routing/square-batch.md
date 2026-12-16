# Equal-sign exchanges and short skew intervals by collective spin

Research derivation, 15 December 2026. Let $b$ be the length of a skew
interval in a tableau of ambient size at most $N$. Count bounded-arity
gates, with a fixed finite basis and no free indexed memory. Tildes
hide fixed powers of $\log(2N/\epsilon)$ for clean error $\epsilon$.

**Result for the dense staircase test.** On an antichain of $b$ cells
(two cells never in the same row or column), the proposed costs are

* $\widetilde O_\eta(b^{3/2+\eta})$ for the stable exchange of any two
  consecutive horizontal runs, or of two vertical runs, in their signed
  coordinates,
* $\widetilde O_\eta(b^{5/3+\eta})$ for the controlled Young action of
  **any** permutation of the interval, assuming the project's existing
  full QFT and mixed-exchange upper bounds.

Here $\eta>0$ is any fixed constant. These bounds include the
[short-interval example](skinny-bands.md#5-why-this-does-not-close-the-recursion)
with one extra cell per row on the staircase of lengths $2b,2b-2,\ldots,2$.
No extra gap between cells is required. This removes a quadratic
charge on that family, including arbitrary coherent orders.

More generally, suppose each row and column of the interval contains at
most a fixed $K$ cells. Put $\rho=K/(K+1)$. The two exponents become
$1+\rho+\eta$ and $2-1/(K+2)+\eta$. This does not yet handle growing
$K$ uniformly, or the open square of the full transform. The derivation
is a circuit proposal with finite algebra checks. The Hamiltonian
simulation and complete recursion have not been compiled end to end.

## 1. A single spin rotation exchanges both runs

Use first horizontal runs of lengths $k,d-k$ on a fixed skew interval
with $d$ cells. The two runs need only fit a public cap $d\le b$.
Let $D$ be the skew Young action of $S_d$. Put
$W_k=D^{S_k\times S_{d-k}}$ for the space of vectors invariant
within the two runs. The common skew diagram must have column height
at most two. In each column of height two the upper cell belongs to
the first run and the lower cell to the second. These cells are forced.

The remaining cells have strictly increasing contents $x_1,\ldots,x_a$
in left-to-right order. Indeed on moving to the right the column top
and bottom row indices can only decrease. Adjacent free cells within
a row have consecutive contents. A change of row costs at least two
in content. In each row the forced first-run cells are to the left
of the free cells and the forced second-run cells are to their right.
Thus the legal subsets of free cells in the first run are exactly
prefixes in each consecutive chain. Use the bit $z_i=1$ for inclusion.
The [normalized positive strip vectors](../induction/batched-induction.md#2-a-signed-strip-of-arbitrary-size)
give an orthonormal basis $v_z$ of $W_k$ for each $k$, with
$|z|=k-f$ where $f$ is the number of height-two columns.

Embed the direct sum over $k$ into the simultaneous invariants of
$D$ and the permutation of $d$ binary factors by
$$
    v\ \mapsto\ \binom dk^{-1/2}
       \sum_{|A|=k}D(s_A)v\otimes|A\rangle .
$$
Here $s_A$ sends the first $k$ positions to $A$ and the others to its
complement, preserving order in each. The embedding is onto by the
stabilizer condition on the coefficient at $A=[k]$. Complementing
all bits acts on these coordinates by the stable exchange. Specifically
the coefficient at $[d-k]$ comes from the last $k$ positions.

The binary raising sum has matrix entry
$\sqrt{(k+1)(d-k)}\langle v_{z+e_i},v_z\rangle$ on adding one free
cell. To see this, at the new reference subset $[k+1]$ there are
$k+1$ possible predecessor subsets. Their shuffles are permutations
of the first $k+1$ positions and vanish from the overlap by
invariance. The ratio of binomial normalizations gives the factor.
Non-nested cell sets have zero overlap. For nested sets the common
paths have cell $i$ precisely at position $k+1$. The first and last
box probabilities of the two strips give the amplitude
$$
   \prod_{y\ {\rm first}}\sqrt{1+1/(x_i-y)}
   \prod_{y\ {\rm second},\,y\ne x_i}\sqrt{1-1/(x_i-y)} .
$$
The first product uses the old first run. A forced column with
contents $y,y-1$ contributes exactly one since
$(1+1/(x_i-y))(1-1/(x_i-y+1))=1$. No free cell shares a content
with a forced cell, by the same column order argument.

Consequently raising plus lowering on the subset coordinates is
$$
 H=\sum_{i=1}^a H_i,\qquad
 H_i=X_i\prod_{j\ne i}\sqrt{I-Z_j/(x_i-x_j)}.                \tag{1}
$$
$X_i$ flips bit $i$ and $Z_j$ is $+1$ on zero. The formula defines
a Hermitian extension on *all* bit strings. A flip violating a chain
prefix has a zero factor at the offending adjacent cell, so the legal
subspace is invariant. Since $\exp(i\pi X/2)=iX$, the exchange is
$$
                      i^{-d}\exp(i\pi H/2).                 \tag{2}
$$
The phase uses **all** cells. Even when every column is forced it
reproduces the sign of the physical exchange.

For two negative runs transpose the shape, negate contents and twist
the ordinary words by their permutation parity relative to a fixed
order of the physical cells by increasing original content, breaking
ties by increasing row. This changes every adjacent Young generator
to its negative. On each negative run the internal parity cancels
the sign of the [signed vector](../induction/batched-induction.md#2-a-signed-strip-of-arbitrary-size).
Only cross-run inversions in the fixed order remain. Apply that phase
on both ends and the block sign $(-1)^{k(d-k)}$ together with (2)
for the transposed cells.

Form the merged cell list, forced pairs, free labels and signs by
sorting and segmented scans. The geometry is the invariant union
of these two runs. It can be erased from the output. No other cells
of the ambient partition enter this calculation.


## 2. A bound on interacting Pauli terms

Only horizontal run length along each row of the **union** needs
to be bounded by $K$ for (1). Each consecutive chain has length
at most $K$. In any interval of $u$ integers there are at most
$\rho u+O(1)$ active contents. Partial summation on either side
of $x_i$, using at most $b$ points past distance $b$, gives
$$
 \sum_{j\ne i}\frac{1}{|x_i-x_j|}\le 2\rho\log_e b+O(1).
$$
Use natural logarithms here. Expand each factor of (1) as
$u_{ij}I+v_{ij}Z_j$. Then
$$
 u_{ij}+|v_{ij}|=\sqrt{1+1/|x_i-x_j|},\qquad
 \frac{|v_{ij}|}{u_{ij}+|v_{ij}|}\le\frac1{|x_i-x_j|}.
$$
These estimates include gap one. The sum of absolute coefficients
of the words at pivot $i$ is bounded by $L=C_K b^\rho$.
A word at that pivot is $X_i$ times a subset of $Z$ factors.
In the absolute distribution the decorations are independent
with the displayed probabilities.

This same bound holds when simulating any sublist $I$ of $s$ adjacent
pivots in **sorted content order**, with the spectator bits fixed
coherently. The Hamiltonian is
$$
 H(I)=\sum_{i\in I} c_i X_i\prod_{j\in I\setminus\{i\}}
             (u_{ij}I+v_{ij}Z_j),\qquad
 c_i=\prod_{j\notin I}\sqrt{1-(-1)^{z_j}/(x_i-x_j)}.
$$
Classical controls may be entangled with the simulated state.
The norm estimates hold independently of their values.
For all $i$ in a child interval the new $c_i$ can be computed from
the parent $c_i$ and the other active records of the parent in
$\widetilde O(s)$ gates. Evaluate the log absolute differences to
the spectator contents and their shifts by $\pm1$, then exponentiate
half the difference of the two sums. Exact coincidences are zero
flags. This is the [dyadic log-potential computation](../induction/time-cuts.md)
with signed integer charges. Each child scans only its immediate
parent's active list. Every nonzero factor product lies between
$b^{-O(1)}$ and $b^{O(1)}$ by the harmonic estimate, so fixed
additive precision in the logarithm costs logarithmic guard bits.
The child never changes the other bits and its controls uncompute
on return.

Here is a useful bound including the cost of selecting the words.
For a partition of $I$ into groups, write $H(I)=\sum_g A_g$.
Consider any fixed degree $p$ of nested commutators of $p+1$
group Hamiltonians, summing over group indices subject to any
efficiently testable schedule restrictions. Each group may occur
in $O_p(1)$ stages with bounded real coefficients. There is a
linear combination of unitaries with normalization at most
$$
                   C_p s L^{p+1}\log^p(2b)                 \tag{3}
$$
and $\widetilde O_p(s)$ selection and preparation gates, before
any external conjugations. This statement allows evaluating
each selected expression in its own conjugating frame.


Choose the innermost pivot uniformly among $s$ slots. Each further
word in a nonzero nested Pauli commutator must anticommute with
at least one earlier word. Otherwise it commutes with their product.
A fresh pivot must therefore occur as a decoration on an earlier
word or have an earlier pivot as its own decoration. A repeated
pivot is allowed without a constraint. Choose a connecting earlier
word, a direction and the distance in sorted rank, giving rank gap
$r$ a probability at least $c/((1+r)\log(2s))$ including $r=0$.
For example, draw a dyadic scale uniformly, then a uniform offset
in its band and a side, rejecting out-of-range choices. Mark the
required decorations on the chosen words. For a fresh pivot each
forced decoration has probability at most $1/r$ by the gap bound.
No decoration is forced twice since the newly introduced pivot
has never occurred as a pivot earlier and its own word is new.

Draw the unforced decorations in the product distributions.
Keep just the first valid connecting witness by a fixed rule for
each fresh pivot, and use a unique previous occurrence for repeats.
This eliminates overcounting without removing a possible word tuple.
Reject zero commutators. Select the stages from the constant number
for each pivot and reject disallowed schedules. The ratio of each
absolute term coefficient to its proposal probability is bounded
by (3), using $2^p$ for the commutators and the product of the
probabilities of the forced bits. Compute the ratio, apply a success
rotation and the appropriate Pauli product and phase, then reverse
the preparation. The list of $O_p(1)$ pivots and all their decorations
take $O_p(s)$ records. All products, connectors and parity tests
can be evaluated by scans, including the indexed pivot reads.
No success rotation divides by a small product of probabilities
of the unforced bits, since these cancel exactly. The forced
probabilities can be computed using the difference of two square
roots in rationalized form. The selector uses only the invariant
controls and the sampled records, so reversing it preserves the
changed active state.

## 3. Correcting each product step at logarithmic precision cost

We give the error circuit explicitly because increasing the order
of a plain product formula with the requested accuracy would
change the precision claim. Fix a small $\sigma>0$. Choose an even
constant $p$ with $(p+1)\sigma>1$ and let
$$
     h=c_p b^{-\rho-\sigma}/\log(2b).
$$
Use either sign of (1). A call at any level simulates $H(I)$
for a supplied time $|t|\le h$ on its active list. Take a
[symmetric order-$p$ Suzuki product](https://arxiv.org/abs/1912.08854)
$S(t)=\prod_{j=1}^J e^{-it B_j}$ for $H(I)$, where $B_j$ is
a signed constant times one $A_g$. Each group occurs only $O_p(1)$
times, and individual coefficients can be taken of magnitude at most
one by subdividing any larger stage a constant number of times.
Suppose for now that the child evolutions are exact.

Let $G(t)=i S'(t)S(t)^\dagger$. Write $\mathcal A_j(t)$ for
conjugation by $e^{-it B_j}$. Then
$$
     G(t)=\sum_j \mathcal A_1(t)\cdots\mathcal A_{j-1}(t) B_j .
$$
All Taylor coefficients through degree $p-1$ of $G(t)-H(I)$
vanish by the order of $S$. Expand each conjugation from the
inside out. With $q$ degrees still available, take powers $0$
through $q-1$ of $-it\,\mathrm{ad}_{B_l}$ with the usual reciprocal
factorials and use the exact remainder
$$
 \int_0^1 \frac{(1-v)^{q-1}}{(q-1)!}\,
    \mathcal A_l(vt)(-it\,\mathrm{ad}_{B_l})^q\,dv .
$$
On a remainder stop expanding and leave the outer prefix untouched.
On a power of degree $u$ continue outward with $q-u$.
Starting at $q=p$ leaves only $p$-fold commutators, each conjugated
by a prefix with a partial last stage. Their stage indices are
nonincreasing from inside to outside, strictly below the initial
pivot stage. Multiplicities of the indices give the factorials.
Hence (3) applies without a factor $J^p$. The integral uses a
uniform $v$ with an additional bounded coefficient.


The correction $V(t)=S(t)^\dagger e^{-itH(I)}$ solves
$$
 iV'(t)=S(t)^\dagger (H(I)-G(t)) S(t)\,V(t),\qquad V(0)=I.
$$
Its generator has a block encoding at normalization
$\Lambda=C_p s L^{p+1}\log^p(2b)\,h^p$ by (3), the integral
and the stated prefix conjugations. In particular $h\Lambda=O(1)$
since $s\le b$ and $(p+1)\sigma>1$. In the block encoding apply
the selected conjugating prefix and its inverse around the
selected Pauli word, and the common $S$ and its inverse outside
the combination. One masked pass over all stages suffices for
a coherent prefix. All selector data are independent of the
active qubits once the external controls are fixed.

For clarity, a [truncated Dyson series](https://arxiv.org/abs/1805.00675)
implements the correction with polylogarithmically many calls to the
generator. Subdivide the constant normalized time into pieces with
exponential sum of absolute coefficients at most two. In a piece,
prepare the order with truncated exponential weights and independent
uniform time registers, sorting the times for operator order and
retaining the permutation to reverse this sort. Apply the selected
normalized blocks with independent workspaces in time order, then
reverse the preparations. The factorial tail is below $\delta$
at order $O(\log(2/\delta))$. The extra integral for each remainder
uses an independent uniform register. Mesh sizes polynomial in
$b,N,1/\delta$ suffice, because every exponential in the ideal
formulas is unitary at real time and each derivative has polynomial
norm for fixed $p$. Sorting real time samples and sorting their rounded
values gives corresponding ordered coordinates differing by at most
one mesh spacing. No loop over the mesh is needed. Pad to normalization
two with a zero block. A single oblivious amplitude amplification
step with success amplitude $1/2$ gives clean evolution, with block
error $O(\delta)$ by the cubic formula and vector leakage
$O(\sqrt\delta)$. Apply $S(t)$ to finish. Negative or shorter times
use the corresponding rescaled time interval with the same public
caps. This construction uses the child circuits and their adjoints
as unitaries, including in the selected conjugations.

### Charging recursive calls

Take $m=\lceil b^\sigma\rceil$ groups per node, split consecutively
and as evenly as possible, stopping at singletons. The letter $b$
in these parameters is the *root* capacity throughout the simulation.
The depth is $O_\sigma(1)$. At a singleton the exact controlled
rotation uses $c_i$ and the supplied time. Mask nonexistent sites
and empty groups at every level.

One node of size $s$ uses $\operatorname{polylog}(2N/\delta)$
passes over its children, with constants depending on $p$. Each pass
costs $\widetilde O(ms)$ for refreshing or reversing the child
spectator coefficients, plus the child calls. The cost of giving a
child a selected time includes only a polylogarithmic control on
its public address. Terms and partial stages can be computed from
stage indices, without a separate pass for each commutator tuple.
Across a level the sum of the list sizes before repeated calls is
at most $b$. Since depth is fixed, repeating the passes preserves
a fixed power of the logarithm. The total per outer step is
$\widetilde O_\sigma(m b)$. There are
$O_p(b^{\rho+\sigma}\log(2b))$ outer steps for (2).

One precision budget suffices. At a node, compare its compiled
circuit to the version with exact child calls. A child acts on all
bit strings of its own list, so intermediate parent stages need no
chain promise. With the child spectator values computed and erased
inside that call, the clean implementation approximates the ideal
controlled unitary on the entire active register with its reference.
An adjoint applied with fresh clean workspace has the same estimate.
Use separate or reset-on-ideal-image scratch for each occurrence,
also in the amplification circuit. Telescoping through the ideal
calls adds their vector errors. The number of child invocations
at one outer step is polynomial in $b$ and in the logarithmic
accuracy parameter because depth is constant. Thus budgets inverse
polynomial in $b,N,1/\epsilon$ suffice, using squared tolerances
at the block-to-vector conversions. For the arithmetic one can
compare directly with exact controlled rotations at each ideal
node. Every input coefficient and its nonzero factors use
$O(\log b)$ integer magnitude bits, the number of recursive multiplications
per site along a path is bounded by $b$, and square-root rotations
require at worst double the requested bit accuracy. Clip rounded
probabilities to the unit interval after exact zero tests. A fixed
multiple of $\log(2N/\epsilon)$ bits depending on $p,\sigma$ covers
the guard factors and gate synthesis.

This proves the proposed exponent $1+\rho+2\sigma$ for (2), giving
$1+\rho+\eta$ by fixing $\sigma$ sufficiently small.


## 4. A subquadratic controlled permutation

Use the [band routing schedule](band-routing.md) with its
original extraction and restoration of full irrep indices. The
only recursive skew calls use windows inside the current interval,
so they inherit the row and column bounds. For an active subband
at a variable offset use the containing fixed-width window with
the permutation extended by fixed points. No extra row of padding
is inserted into the ambient interval. The separate calls to the
smaller full $F(w)$ can use the existing $\widetilde O(w^{5/3})$
proposal. They do not need the bounded-chain promise.

Let $w$ be the chunk cap, $e=1/\ell$ the fixed band granularity
and $\tau=1/(K+2)$. For a pair of bands with ordered row exponents
$a\le c$, there are at most $w^{a+e},w^{c+e}$ horizontal runs,
respectively, or $w^{1-a},w^{1-c}$ vertical runs. Each orientation
has total public run capacity $\widetilde O(w)$ by harmonic padding.
Use the following three cases.

* If $c\le\tau$, seed both horizontally and split runs into
  subruns of public capacity at most $U=\lceil w^{1-\tau}\rceil$.
  There are $\widetilde O(w^{\tau+e})$ subruns per side.
  Equation (2) applies to every exchange. Its cost summed over
  all pairs of subruns is at most
  $$
    \widetilde O_\sigma
      (w^{2\tau+2e+(1-\tau)(1+\rho+2\sigma)})
       \le \widetilde O_\sigma(w^{2-\tau+2e+2\sigma}).
  $$
  The equality without slack is $2\tau+(1-\tau)(1+\rho)=2-\tau$.
* If $a\ge1-\tau$, use the transposed negative construction
  with the same bound.
* Otherwise take the first band horizontal and the second vertical.
  The [mixed exchange](../induction/routing.md) on public capacities $H,J$
  costs $\widetilde O(H+J)$. Summing over pairs gives
  $\widetilde O(w^{2-c}+w^{1+a+e})=\widetilde O(w^{2-\tau+e})$.

Every intermediate union for an equal-sign subrun exchange is
a subdiagram of the actual interval in the sense of a subset
of its cells. Its row and column counts can only decrease.
A signed run restricts to its character on any consecutive
subruns. Thus expand to ordinary words and recompress to the
finer signed runs before a whole crossing, then use the inverse
conversion at the other end. The composite stable interchange
preserves both internal orders. The signed orientations and all
subrun lengths can be selected from the saved shapes and public
caps. The [short-chain construction](../induction/skew-short-chains.md)
costs $\widetilde O_K(w)$ per full conversion on these intervals.
Indeed the consecutive contents of a horizontal strip form row
chains, and vertical strips obey the transposed rule.

During the collection of bands within one panel, a band of fixed
index $a$ crosses a list of higher indices. If $a\le\tau$ give
the partners of index at most $\tau$ orientation H and all others V,
leaving the moving band H. If $a\ge1-\tau$ use V throughout.
In the middle use H against V. Reverse these choices on uncollection.
At any exchange of two groups only one pair of indices is active.
This realizes all three cases with $O_\ell(1)$ reseeding stages.
The number of recursive extractions stays $O_\ell(M)$ for subdivision
$M$, independently of the number of subrun crossings.

For any $p_*>2-\tau$ choose $e,\sigma$ small enough that the
nonrecursive exponent is below $p_*$. Both the panel and
arbitrary-action recursions then close with budget $A b^{p_*}$
for sufficiently large fixed $M$ and $A$. In detail, the two
half-size calls in each gather and action have asymptotic budget
ratio $2^{1-p_*}<1$. Assign the gather a sufficiently small
constant fraction of the action budget and the panel a sufficiently
small fraction of the gather budget. Relative to $A b^{p_*}$, the
panel's recursive cost is $O_\ell(M^{1-p_*})$ from smaller actions
and $O_\ell(A^{-1}M^{1-5/3}b^{5/3-p_*})$ from full transforms.
Choose $M$ then $A$ to absorb these and the padded base cases.
The high-order simulation in §3 surrounds **none** of these
extractions. Its bounded depth applies only inside one exchange.
This proves the proposed arbitrary-action exponent.

## 5. What survives without a density assumption

The absolute Pauli expansion is wasteful for a **single** generator.
Fix any bit pattern. Let $P,Q$ denote the occupied and empty sites,
and use $h_i$ for the magnitude of the bit flip (1) on that pattern.
Define
$$
 F(z)=\prod_{j\in P}\left(1+\frac1{z-x_j}\right),\qquad
 G(z)=\prod_{j\in Q}\left(1-\frac1{z-x_j}\right).
$$
In the partial fractions of $F$ the residues $a_j$ are nonnegative
and sum to $|P|$, since the sites are distinct integers. Those
of $G$ are $-b_i$ with $b_i\ge0$ and $\sum b_i=|Q|$.
For $i\in Q$ one has $h_i^2=F(x_i)b_i$. Consequently
$$
 \sum_{i\in Q}h_i
 \le\left(|Q|\sum_{i\in Q} F(x_i)\right)^{1/2}
 \le\left(|Q|(|Q|+|P|(1+\log b))\right)^{1/2}.
$$
In the last step drop the negative fractions and sum positive
reciprocal distances at each pole. Reflect the contents and
complement the bits for the other direction. Thus the absolute
row sums are $O(b\sqrt{\log(2b)})$ on **all** strings. This gives
a block encoding at that scale in $\widetilde O(b)$ gates.
Compute all $h_i$ by the same log potentials, prepare an index with
success amplitude $\sqrt{h_i/\Lambda}$ at $i$ for the public row
bound $\Lambda$, flip the chosen bit and reverse the preparation
at the destination. Distinguish rejected contributions by an
orthogonal flag. The two amplitudes agree because $h_i$ is independent
of the bit being flipped. A single scan per level of a binary tree of
partial sums implements the preparation. The number of calls for
unit physical time still gives a quadratic estimate.

There is a stronger issue with treating nested commutators
independently. Take $b$ sites in consecutive chains of length
$K=\lceil\log b\rceil$ separated by one missing integer, with a
possibly shorter final chain. These are disjoint row segments
of a horizontal strip on a staircase of step $K$, ordered from the
bottom left to the top right. Choose successive sites $i,j$ in
the middle third, with $i$ before $j$, and put all bits strictly
before $i$ to one and all others to zero. This is a legal pattern $z$.
For $d=x_j-x_i\in\{1,2\}$ the matrix element adding both cells has
magnitude
$$
 \left|\langle z+e_i+e_j|[H_i,H_j]|z\rangle\right|
   =\frac{2}{d}\prod_{\ell\ne i,j}
     \sqrt{\left(1+\frac1{|x_i-x_\ell|}\right)
           \left(1+\frac1{|x_j-x_\ell|}\right)}
   =\Omega(b^2).
$$
Indeed the two orders contribute internal factors $1+1/d$ and
$1-1/d$. For either pivot the distances to the other sites on
either side are at most $(1+1/K)r+O(1)$ at rank $r$. Summing the
logarithms gives at least $\frac{K}{K+1}\log b-O(1)$ per side
before the square root, and $b^{K/(K+1)}=\Omega(b)$.

If two disjoint group sums $A,B$ separate these pivots, the same
entry occurs in their commutator because no other pair flips these
two bits. On the legal subspace their norms are at most $b$ by
entrywise domination by the nonnegative matrix $H$ and the spin
realization. In fact for any fixed $p\ge1$,
$$
                 \|\mathrm{ad}_A^p(B)\|=\Omega_p(b^{p+1}).
$$
For $p>1$ interpolate the derivative at zero of
$W(t)=e^{itA}Be^{-itA}$ using the samples $0,h,\ldots,(p-1)h$.
The norm of the interpolated derivative is at most $C_p b/h$.
Taylor's remainder bounds the error by
$C_p h^{p-1}\|\mathrm{ad}_A^p(B)\|$, since the $p$th derivative
is a unitary conjugate up to phase. Taking $h$ a sufficiently large
constant depending on $p$ times $1/b$ proves the claim.

Thus replacing a Pauli normalization by the actual norm of each
nested commutator cannot by itself certify $o(b)$ steps using the
separate absolute commutator bounds of §3. A different grouping,
an exact treatment of the strongly interacting sites, or cancellation
across remainders might still work. This is no lower bound on the
exchange circuit.

## 6. Range and checks

The result does not imply an improved general exponent. The key
charge in (3) uses the density bound on the union of the free chains.
Long chains can push the worst absolute coefficient mass at one
pivot to order $b$, for instance in the middle of one full straight
row. A straight row itself has a trivial exchange. Bounding the
mass uniformly in all possible pivots loses that fact. Dense arrays
of chains of length $\lceil\log b\rceil$ separated by single gaps
also have near-linear maximum mass by the harmonic product. A
general saving will need to treat such chains adaptively or avoid
this absolute coefficient estimate. The independent open growth
rectangle of the full Fourier grid has a matching input and a
different pair of boundary paths, so (2) alone does not supply it.

[Dense checks](../../../tests/test_square_batch.py) and the
[reference calculations](../../../experiments/square_batch.py) compare the
rotation against the actual Young action, including column signs,
check sector leakage, and test a finite conjugation-remainder
identity. An optional grouping estimate for sparse antichain
pivots in the tests is not needed by the recursive bound.
