# A physical sweep for the determinant connection

In the [signed replacement](merge-flow.md), let $k$ count marks
on each axis. Write $L=2+\lceil\log((k+2)/\epsilon)\rceil$.
Fix $c\ge0$ and let $w\le\sqrt k\,L^c$. Work after the parity
twist, so the ordinary letters are symmetric.

**Proposed physical bound.** On all marked target types $\beta$
with $\beta_1\le w$, the signed replacement at **$p=k$** costs
$\widetilde O(k)$ gates. This includes all ranks in those types,
both carriers, arbitrary compatible source types and superpositions
of the sectors. No representation labels are supplied. The axes
can be exchanged throughout if the promised axis is specified.
The same construction on compressed matchings works at every
$p\ge k$. Physical conversion adds $\widetilde O(p+k)$.

The [determinant connection](merge-product.md) reduces this claim
to clean bounded-time evolution of
$$
 Y=(A-A^\dagger)/\sqrt k,\qquad A|x\rangle=
                    \sum_{y\text{ adds an edge to }x}|y\rangle .
$$
We can conjugate by phases of the hole count to change quadrature.
We prove the remaining step. The circuit partitions the sources
into $B=\lceil\sqrt k\rceil$ batches of size at most $B$.
It scans them in order, passing the **list of unused targets**
between batches. A signed combination of repeated sweeps corrects
the effect of their order.

## 1. Erasing one endpoint

Use a fixed partition. Write $h$ for total holes, $h_i$ for holes
in source batch $i$. In the target sector $h\le w$ by horizontal
branching. The internal shape $\lambda$ lies in $\beta$. Hence any
compatible source type has width at most $\lambda_1+h\le 2w$.
All batch operators commute with the target action.

Let $A_i$ add in batch $i$, $C_i=A_i/\sqrt k$, $Y_i=C_i-C_i^\dagger$.
Bound words on the joint subspace
$$
        \mathcal P_D=\{\beta_1\le w,\ \max_i h_i\le D\}.
$$
For a word of length $a$ starting there use $\mathcal P_{D+a}$
throughout. The cutoff $D$ will be polylogarithmic.

For a set of sources $I$ define $R_I$ by summing over erasures
of one occupied source in $I$, recording only the **target**
erased along with the remaining matching. Its Gram is the occupied
count in $I$ plus all moves of an occupied source to a blank in
$I$ with target unchanged. On a fixed local count $q$ occupied,
$u$ blank,
$$
                    \|R_I\|^2\le q+2wu.                        \tag{1}
$$
The moves are the transposition sum on $I$ minus the occupied
transposition sum and $\binom u2$. At a local type $\rho$ adding
a horizontal $u$-strip to the occupied type, this is the strip
content sum minus $\binom u2$, at most $u(\rho_1-u)$ by distinct
columns. Restriction from the full source type gives
$\rho_1\le2w$. Weighting each erased source by a unit phase
retains the estimate by pre- and post-multiplying by diagonal
phases of the occupied set. These commute with the target action.
Weights of modulus at most one follow by convexity.

Let $S_i$ erase an edge in batch $i$ and record its **source**.
Write $S$ for the corresponding full operator. Since the recorded
source determines its batch,
$$
 \sum_i S_i^\dagger S_i=S^\dagger S\le(k+wh)I .
$$
This is (1) with the axes exchanged on the full target set,
using $\beta_1\le w$. Let $T_i$ record any blank source in batch
$i$ without changing the matching. Then
$C_i^\dagger=T_i^\dagger S_i/\sqrt k$ and $T_i^\dagger T_i=h_i$.
Consequently on $\mathcal P_D$,
$\sum_i C_i C_i^\dagger\le(D+1)(1+w^2/k)I$.
For the other order cancel disjoint additions and deletions.
With $q_i$ the occupied count in batch $i$ the result is
$$
 k[C_i,C_i^\dagger]=S_i^\dagger S_i+
                        R_i^\dagger R_i-q_i I-h_i h I .
$$
Here $R_i$ abbreviates $R_{I_i}$ on the batch. Thus
$$
 \left\|\sum_i C_i^\dagger C_i\right\|_{\mathcal P_D},
 \quad\left\|\sum_i C_i C_i^\dagger\right\|_{\mathcal P_D}
                   \le (D+2)(1+w^2/k).                         \tag{2}
$$
These are compressed positive forms. They bound both appending a
batch index and removing one, with the cutoff increased as needed.

## 2. A commutator counts its distinct batches

For disjoint batches the only surviving term is a transfer
of a target between them,
$$
       [C_i,C_j^\dagger]=R_i^\dagger R_j/k,\quad
       [C_i,C_j]=[C_i^\dagger,C_j^\dagger]=0 \qquad(i\ne j).     \tag{3}
$$
A transfer commutes with all letters from a third batch. It
does not inspect any free target or change that set. In (3)
one or both batches can be unions with separate phase weights
on their members and the corresponding conjugations in the Gram.

Consider a nested commutator of $a$ letters $C_i,C_i^\dagger$.
If nonzero with $g$ distinct batches, it satisfies
$$
                             g\le a/2+1 .                       \tag{4}
$$
Expand into individual edge additions and deletions, viewed as
matrix units on source and target registers storing partners or
blanks. They preserve the consistent subspace. The graph of
touched sources and targets must be connected since disjoint
components commute. Contract sources within each batch, ignoring
parallel edges. If a target appears $q$ times, at most $1+q/2$
distinct batches touch it in any nonzero product order. It can
lose an initial edge, acquire a final edge, and every intermediate
edge must be created and then deleted at that very same source.
A nonzero commutator has at least one such product order.
With $t$ targets the number of distinct incidences is thus at
most $t+a/2$ and at least $g+t-1$. This proves (4).

**Summed bound.** Fix $a\ge2$ and any weak ordering of its
batch indices, including prescribed equalities. Sum a right-nested
commutator over those indices. On $\mathcal P_D$ its operator norm
into the full space is at most
$$
      \big[C_0(a+1)(D+a+2)(1+w^2/k)(1+\log B)\big]^{C_0 a}.      \tag{5}
$$
This includes $Y_i$ by expanding the signs. The argument handles
the extra power in (4) and works without first pruning by (4).

Separate each distinct index into its own color class. For
$g$ indices randomly color the batches with $g$ colors, insist
on a prescribed color per index, average and multiply by $g^g$.
Expand each strict inequality between successive indices in
the ordering by its finite Fourier series on differences modulo
$2B$. The indicator of the interval $1,\ldots,B-1$ has Fourier
absolute sum $O(1+\log B)$ by the geometric sum formula.
It suffices to bound independent sums of indices in disjoint
classes with modulus-one weights. These steps are for analysis
only.

Call a variable a singleton if it occurs once. Move each
singleton bracket down to individual letters using the
derivation rule for commutators. If the innermost letter is a
singleton, exchange the last two letters with a sign first.
Two singletons paired together commute with every other variable
by (3), so their term vanishes except at length two. In that
case the summed pair has norm at most $(k+2w^2)/k$ by (1).
A singleton that hits an already formed transfer involving
other variables gives zero for the same reason. Every surviving
singleton therefore attaches to one occurrence of a repeated
variable, yielding one transfer. This costs at most $a^a$ terms.

Sum each attached singleton immediately. In place of an occurrence
of variable $i$ we now have $R_I^\dagger R_i/k$ or its adjoint,
with $I$ the weighted union for the singleton. Both have norm on
the relevant sectors at most
$$
           \frac{\sqrt{(k+2w^2)(B+2w(D+a+1))}}{k}.
$$
For the adjoint estimate we may project the output to the same
target sector and the enlarged cap since transfers preserve the
target action and move only one hole. The sum over $i$ of the
squares of these norm bounds is polynomial in the parameters in
(5), with no power of $B$.

Expand the remaining brackets into products. Process each product
from right to left. At the first occurrence of each repeated
variable append its index in an orthogonal register and apply
that indexed operator. The norm cost is the square root of the
column sum of squares, bounded by (2) or the transfer estimate.
At its last occurrence remove the register by the corresponding
row operator with the adjoint estimate. Intermediate occurrences
are block diagonal in this register. This argument sums even
crossing repetitions without any dimension factor. Together
these estimates give (5).

## 3. Extrapolating a sweep

Fix a small real time $t$ and set
$$
 V(u)=e^{uY_1}\cdots e^{uY_B},\qquad
 W_r(t)=e^{-tY}V(t/r)^r,\quad r=1,2,\ldots .
$$
We claim that for $J=\lceil C_1 L\rceil$, $|t|\le L^{-C_2}/C_2$,
on $\mathcal P_D$ with $D\le (C_1L)^{C_1+c}$, there is an
operator polynomial
$$
 W_r(t)=I+\sum_{a=1}^{J}t^a P_a(1/r)+O(2^{-J}),\qquad
             \deg P_a\le a,\quad P_a(0)=0.                     \tag{6}
$$
Choose constants large enough for the local precision, with
$C_2$ chosen last. Only $r\le\mathrm{poly}(J)$ is needed.

**Generator coefficients.** Differentiate the product and put
$G_r=W_r'W_r^\dagger$. It is $-Y$ plus one term per factor,
its generator $Y_i/r$ conjugated by the product of all preceding
factors including $e^{-tY}$. Its constant term vanishes.
The degree $a\ge1$ coefficient is a sum of right-nested
commutators of length $a+1$. Among the $a$ outer brackets some
come from $-Y$, with no order restrictions. For the others,
fix the weak order of the copy indices in $1,\ldots,r$,
including the differentiated factor, and the weak order of
all batch indices. Check the lexicographic ordering for the
preceding factors. Multiple uses of the same exponential give
the usual inverse factorials. If $q$ letters including the
derivative come from the repeated product and $u$ distinct
copy indices are used, the scalar from repetitions is
$\binom ru/r^q$. This is bounded by one and polynomial in $1/r$
of degree at most $q-1\le a$.

The constant in $1/r$ of each positive degree vanishes after
summing. Only terms with all $q$ copies different survive and
the independent batch sums then give iterated brackets of $Y$
with itself. There are at most $(C(a+1))^{C(a+1)}$ order
patterns. By (5) the coefficient norm for $1\le a\le J$ on
$\mathcal P_{D+2J}$ is at most $M^{a+1}$ for a fixed
$M=\mathrm{poly}(L)$. It changes each local hole count by at
most $a+1$.

**Remainder on the whole space.** A crude bound with a polynomial
factor in $k$ suffices at degree $J$. For each conjugation expand
from innermost to outermost, stopping after $J$ brackets in
total. Equivalently use the iterated Duhamel formula for a
piecewise constant succession of conjugations. The remainder
has $J$ brackets on the differentiated generator followed by an
exact outer conjugation, an isometry in operator norm.

Here is why the number of batches does not cost $B^J$ even
for this crude bound. At length $a=J+1$ fix all copy numbers
and an abstract equality pattern of the individual source and
target vertices. Each assignment of actual indices determines
every batch involved, so the product ordering only imposes
inequality tests on those indices. The sum of absolute copy
weights is at most one for each choice of which brackets are
from $-Y$, since each copy choice has factor $1/r$. One may
also fix the batch of the outermost bracket at extra cost $B$,
so the remaining exact outer conjugation is common to the
assignment sum at each integration point. For the integration
within that last factor use its fractional time in $[0,1]$.
The normalized simplex and order constraints have weights at
most one after extracting $|t|^J$.

Discard disconnected attachments before expanding the brackets.
The [two-sided assignment bound](merge-local-flow.md#2-counting-one-nested-commutator)
on a surviving product is at most
$k^{3/2+(a-1)/2} k^{-a/2}=k$. Indeed an initial edge has
assignment exponent $3/2$, each connected attachment adds at
most $1/2$ and every letter has coefficient $1/\sqrt k$.
Constraints and bounded weights on an assignment cannot
increase the positive row and column bounds for its pattern.
There are at most $(C a)^{C a}$ patterns including product orders.
This proves a remainder bound
$kB(CJ)^{CJ}|t|^J$. In particular it holds without any batch
hole promise on the states inside the exact outer conjugations.

**Solution coefficients.** Solve $W_r'=G_r W_r$ by matching
coefficients through degree $J$. Each product in degree $a$
uses a total of $a$ letters because integration adds one
degree at every step. Thus the cap increases by at most $a$.
The coefficient is bounded by $(2M)^a$ on $\mathcal P_D$
by summing over compositions of $a$, and has the polynomial
properties in (6). Substitute this finite polynomial into
the equation. Products of retained terms with total degree
at least $J$ are bounded by a geometric tail using the cap
$D+2J$. The generator remainder can act on the whole polynomial
by the previous paragraph. Increase $C_2$ so both errors are
at most $2^{-J}$, using $J\ge C_1\log(k+2)$. The exact generator
is skew, so integrating the defect incurs no growing propagator
norm. This proves (6), including negative times by reversing signs.

For $m=J+1$ take $R=\lceil32m^4(1+\lceil\log_2 m\rceil)\rceil$
and $r_i=\lceil R/i^3\rceil$, $1\le i\le m$.
The [cubic interpolation bound](merge-fixed.md#7-stable-interpolation-even-with-growing-h)
at zero gives real weights $\theta_i$ of absolute sum less
than seven. They interpolate (6) on the nodes $1/r_i$. Hence
$$
        \sum_i\theta_i V(t/r_i)^{r_i}
                 = e^{tY}+O(2^{-J})\quad\text{on }\mathcal P_D .\tag{7}
$$
All extrapolation weights can be computed with polynomially many
bits in $J$ from the rational Lagrange products.

## 4. One sweep costs a scan up to logarithms

**Choosing the batches.** Prepare a uniform source permutation,
permute the input into batches, and undo both after the linear
combination. This gives an average over partitions in the clean
block. For a basis matching with at most $w$ holes, the probability
that some batch exceeds $D$ holes is at most
$B(eBw/(kD))^D$ by a union bound on $D$ samples. Take
$D=\lceil C_3(L+Bw/k)\rceil$ with a sufficiently large constant.
Both the bad event and its conjugation by the routing permutation
are diagonal in the matching basis. Thus the norm of bad branches
on every superposition is at most the square root of that bound.
Use error two per unitary there. The target $e^{tY}$ is unchanged
by the permutation. The cap assumption in (7) now holds at the
start of the segment except for negligible amplitude.

**Implementing a factor.** In source order store a target label
or blank per source and keep a packed sorted list of unused
targets, padded to $w$ entries. It can be computed and erased
by sorting. On the promised type, $h\le w$ is exact even during
an individual factor. Use $[h\le w]Y_i[h\le w]$ and zero outside,
since the promise reduces each $Y_i$. On inputs with more than
$w$ holes one can bypass the simulation. In a batch the exterior
sources are idle. Only its $B$ slots and the shared list are read.
A deletion returns its target to the list, and an addition takes
one target from it.

Further compress the local generator to $h_i\le D_*$, with
$D_*=D+Q r_{\max}+1$, $Q=\lceil C_4 L\rceil$ and
$r_{\max}=\max_i r_i$. This gives a Hermitian simulation block
after multiplication by $i$ at scale
$$
                  2\sqrt{B w D_*/k}=\mathrm{poly}(L).
$$
For deletion there are at most $B$ proposals forward and
$D_* w$ reverse, indexed by a blank and a free target. Use the
geometric mean by overlap, with invalid proposals separately
flagged. Both proposals are recovered from the pair of endpoint
words. Each query takes $\widetilde O(B+w)$ gates by scans and
sorting, as does a bounded-time evolution including the polynomial
in $L$ factors. Thus all $B$ factors together cost
$\widetilde O(k)$, with no indexed memory assumption.

**Why the local cap suffices.** At sweep number $u$ require a
batch before its update to have at most $D+(u-1)Q$ holes.
From this range the compressed evolution reaches the top
boundary $h_i=D_*$ only at Taylor orders at least $Q$. Its
amplitude there throughout the factor is at most
$\sum_{v\ge Q}(|t|\,2\sqrt{B w D_*/k})^v/v!$, negligible by
increasing $C_2$ after fixing the caps. Duhamel therefore
bounds the error against the full factor by this tail times
a polynomial in $k$. The same tail bounds the amplitude above
$D+uQ$ just after the update. Other batches preserve this count.
Formally insert the successive count projections for the proof,
bounding the difference from each unprojected product by telescoping
on these controlled inputs. The number of updates is polynomial
in $k,L$, so $Q$ suffices. The projections are unnecessary in
the circuit.

**Cleaning up.** Form the signed combination (7) with blank
work and the partition average at fixed normalization seven.
All ideal compressed products and the average commute with
target relabeling, as do their adjoints. On the entire target
promise the block is within the chosen local tolerance of
$e^{tY}/7$ in norm. Standard singular value amplification or
polar transformation with constant cutoff gives a clean
evolution there. One can first analyze the ideal blocks and
then telescope synthesis errors across the queries. Both signs
of $t$ and coherent bounded times use common caps and weights.
Use polynomially many in $L$ such short segments for a bounded
time, allocating precision among all calls. Combining this with
the [residual simulation](merge-product.md#6-clean-simulation)
gives the claimed cost.

## 5. Coverage and boundary

This includes the staircase $\alpha=\beta=(d,d-1,\ldots,1)$ at
$k=d(d+1)/2$ with $2^d$ independent channels and arbitrary
carriers. At the [interior example](merge-determinant.md#5-size-verification-and-the-next-obstacle)
the 84-row margins have width 84 at $k=3570$. The algorithm
does not visit those channels one by one.

There is also an average statement on the **whole** partial
matching space. On a given matching of size $n=k-h$, the
internal permutation has the Plancherel shape distribution
by Schur orthogonality. For $u\ge1$,
$$
     \Pr(\lambda_1\ge u)\le\binom nu/u!\le(e^2 n/u^2)^u .
$$
Indeed ordinary RSK identifies this distribution with the
increasing subsequence length of a uniform permutation. Use a
union bound on the $u$ positions. Since $\beta_1\le\lambda_1+h$,
choosing $w=H+\lceil C(\sqrt k+L)\rceil$ gives small error on
**each basis matching** with $h\le H$ for any
$H=\widetilde O(\sqrt k)$. The error on an omitted component is
at most twice its norm.

Under the uniform distribution on all matching names the counts
$N_h=\binom kh^2(k-h)!$ satisfy
$N_{h+1}/N_h=(k-h)/(h+1)^2\le1/4$ above $2\sqrt k$.
Taking $H=\lceil2\sqrt k+C L\rceil$ therefore makes the remaining
fraction at most $4^{-CL}$ up to a constant. Increasing precision
by a constant factor in the logarithm gives normalized Frobenius
error at most $\epsilon$ for the entire isometry, with initialized
work included. By the same counting the dimension fraction of
the omitted sector is exponentially small in $\sqrt k$ if the
cutoff is a sufficiently large multiple of $\sqrt k$.
These statements use the counting measure on partial matchings.
Neither implies a worst-case error bound on arbitrary coherent
superpositions outside the width promise.

For instance the uniform complete matching has marked type
$(k)$ after the twist even though every one of its basis
components is in the zero-hole orbit. The sweep bounds lose
powers through $w^2/k$ in (2), through the size of the free
list, and through the local hole cap. The determinant residual
also uses that ratio. The [subset method](merge-subsets.md)
instead covers all marked types for polylogarithmic input
holes. A single quasilinear circuit for the unpromised
operator norm remains open.

The [width and hole tradeoff](merge-tradeoff.md) extends this
construction to larger widths by limiting the storage used by
the free list throughout an evolving low-hole column.

The [finite checks](../../../tests/test_merge_sweep.py) use
[small physical matrices](../../../experiments/merge_sweep.py)
to test the transfer algebra, batch corrections and extrapolation.
They also build the determinant derivative using swap sums
without Young labels. At $k=2,3$ numerical integration with
extrapolated rotations and the full residual gives operator
errors below $10^{-9}$ against direct polar matrices at $p=k$.
The bare rotation has error above $0.2$ in both cases.
These checks use dense arithmetic, short geometric repetition
lists and a classical ODE solver. They do not simulate the
fault-tolerant implementation or its large precision cutoffs.
The cost argument is asymptotic. The large log powers in the
proof make the circuit estimates unsuitable as practical gate
counts.
