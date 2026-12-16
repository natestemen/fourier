# Quasilinear extension from any prefix subgroup in Young coordinates

15 December 2026. Let $\iota_{m,n}|g\rangle=|g\oplus 1_{n-m}\rangle$
for $0\le m\le n$. Use the usual real Young basis on both groups.
The candidate bounded-arity circuit in this note implements
$$
 \boxed{\quad W_{m,n}=F_n\iota_{m,n} F_m^\dagger
          \qquad\text{in }\widetilde O(n)\text{ gates}.\quad}    \tag{1}
$$
The bound includes clean vector error $\epsilon$, superpositions of
all legal input labels, and adjoints on the image. No Fourier call
is made. The largest row and the number of rows of the starting
partition are unrestricted. The case $m=0$ is
[identity-column preparation](plancherel-path.md), for which
there is also a finite determinant proof. The [block extension](tilted-blocks.md) also permits the
added points to move within consecutive blocks. The construction
here implements the reflection about permutations fixing a prescribed
terminal interval, directly in the Fourier basis.

## 1. The exact isometry

Write $d_\mu$ for the number of standard tableaux of $\mu$. If
$\mu\vdash m$ and $P,Q$ are any two of its tableaux, then
$$
 W_{m,n}|\mu,P,Q\rangle
   =\sum_{\lambda\supseteq\mu,\ |\lambda|=n}
      \sqrt{\frac{m!\,d_\lambda}{n!\,d_\mu}}\,
       \sum_{T\in{\rm SYT}(\lambda/\mu)}
                      |\lambda,PT,QT\rangle .                 \tag{2}
$$
Here the appended labels of $T$ run from $m+1$ to $n$. Restriction
of each matrix of $g\oplus 1$ to the first $m$ letters is block
diagonal with one block per suffix. Schur orthogonality against
$F_m^\dagger$ gives (2), including its positive sign. Equivalently,
from shape $\sigma$ of size $s$ choose an addable content $x$ with
probability
$$
       q_\sigma(x)=d_{\sigma+\square_x}/((s+1)d_\sigma).
$$
The probabilities telescope to the square of the coefficient in
(2). Each path has the same weight conditional on the endpoint.
There is no rejection on any specified endpoint.

We prove a uniform atom estimate after $k$ additions from **any**
deterministic $\mu$. Section 3 then shows how to prepare the positive
path amplitudes without scanning all $n$ rows in each batch.

## 2. A bound independent of the initial shape

Let $L$ be a large integer multiple of
$\lceil\log(2(n+2)/\epsilon)\rceil$ and $Y=C L^3$ with a sufficiently
large absolute $C$. Simultaneously for $0\le k\le n-m$, except
with probability $\operatorname{poly}(n,L)e^{-L}$,
$$
          \max_x q_{\sigma_k}(x)\le H/\sqrt{k+1},
                          \qquad H=O(Y).                       \tag{3}
$$
Here $\sigma_k$ is the random shape after $k$ steps. The time
variable in the denominator is the **number of additions**, even
when the initial diagram is large.

Use the [growth Cauchy transform](plancherel-path.md#1-forward-probabilities-and-their-concentration)
$G(z)=\sum_x q_\sigma(x)/(z-x)$ in the upper half-plane. It has
negative imaginary part. Add boxes in continuous time at rates
$q_\sigma(x)$, with total rate one. Each addition at $x$ moves
one particle by one in the product formula and gives exactly
$$
                 G_{\rm new}(z)/G(z)=(1-(z-x)^{-2})^{-1}.    \tag{4}
$$
Take a deterministic initial point and follow $\dot z_s=G_s(z_s)$
until time $n$ or height $Y/2$, whichever comes first. Use the lower
half-plane branch for $\log G$. Between jumps
$(d/ds)\log G_s(z_s)=G'_s(z_s)=-\sum_x q_x/(z_s-x)^2$.
The conditional mean of its jump increments per unit time cancels
this term, up to $O(\sum_x q_x/|z_s-x|^4)$, by expanding the log
of (4). The same sum bounds the variance rate up to a constant.
Writing $y_s=\operatorname{Im}z_s$, we have
$$
 \int\sum_x q_x/|z_s-x|^4\,ds
   \le\int(-\operatorname{Im}G_s(z_s))/y_s^3\,ds
   \le 2/Y^2.
$$
Each jump is $O(Y^{-2})$. For either signed coordinate of the
compensated jumps $Z_s$, exponentiating $Y Z_s$ and subtracting in
the exponent the integrated rates of $e^{Yb}-1-Yb$ for increments
$b$ gives a mean-one martingale. The subtracted term is bounded
by an absolute constant by the integral above. Stopping at the
first exceedance gives, outside probability $O(e^{-L})$,
$$
             |\log G_s(z_s)-\log G_0(z_0)|=O(L/Y)             \tag{5}
$$
throughout. These estimates also follow by first stopping after a
fixed number of jumps, then taking that bound to infinity. There
are almost surely finitely many jumps on $[0,n]$.

As in [the deletion argument](tableau-characteristics.md#choosing-an-endpoint-after-seeing-the-shape),
the characteristic used at the end cannot be selected retrospectively
without a uniform estimate. Take a deterministic mesh of spacing
$(n+Y+2)^{-10}$ over $|\operatorname{Re}z|\le 3(n+Y+1)$,
$Y\le\operatorname{Im}z\le 3(n+Y+1)$, including its boundary, and
union bound (5). The backward solution from any $x+\mathrm i Y$
with $|x|\le n$ stays in this box by $|G|\le1/y$. For two forward
curves the Cauchy–Schwarz bound is
$$
 |G(z)-G(w)|\le |z-w|
 \sqrt{\frac{-\operatorname{Im}G(z)}{\operatorname{Im}z}
           \frac{-\operatorname{Im}G(w)}{\operatorname{Im}w}}.
$$
By the arithmetic-geometric mean bound, separation grows by at
most the square root of the product of the starting heights divided
by the product of the current heights. Hence the neighboring mesh
curve cannot stop before the desired endpoint, and its deviation is
inverse polynomial. Since $|(\log G)'|\le1/y$, this changes (5)
only within its stated error.

For each integer $1\le k\le n-m$ condition on exactly $k$ jumps
at time $k$. This event costs only $O(\sqrt{k+1})$ in probability
by the Poisson mass at its mean, and leaves the discrete path law
unchanged. The terminal support is now in $[-n,n]$. Maximize
$A=-\operatorname{Im}G_k(x+\mathrm iY)$ over integers in this interval.
At the maximizing point, $|G_k|\le C' A\log(2n+2)$.
Indeed each interval of $\lceil Y\rceil$ consecutive support sites
has total mass $O(Y A)$ by testing the imaginary part at a site
in the interval. Summing absolute Cauchy terms interval by interval
then gives a harmonic sum. Since $(L/Y)\log(2n+2)$ is small, (5)
implies $-\operatorname{Im}G_s(z_s)\ge A/2$ on the entire curve
ending at that point. It follows that
$$
             y_0\ge Y+k A/2,\qquad A/2\le |G_0(z_0)|\le 1/y_0 .
$$
Thus $A\le2/\sqrt k$ and every atom is at most $Y A$.
A union bound over $k$ proves (3), with the initial case trivial.
The conditioning and mesh are analysis only. No constants depend
on the starting shape.

## 3. An auxiliary square of quadratic area with short records

Use side $D=8(n+1)$ in [the reflected walk](plancherel-path.md#2-correcting-a-reflected-hook-walk).
Every addable content has $|x|\le n$ on every true path, so each
proposal succeeds with probability exactly $1/2$ after averaging
over its corner. The complement down atom is at most $2q_*$.
At elapsed step $k_0$ take a batch of length
$$
 B=\min\{n-m-k_0,\ \max(1,\lfloor\sqrt{k_0+1}/(C_1 H)\rfloor)\}
$$
for large enough $C_1$. The common tapes, contraction and inverse
conditional preparation in [§§3–4 of the path proof](plancherel-path.md#3-scheduling-many-growth-steps-together)
apply with (3) and scheduled size $s=m+k_0+j-1$ at slot $j$.
For the row-repair rule subtract counts, clip and sort the
complementary row lengths. Smoothing the hop capacities is still
essential for coupling. There are $\widetilde O(\sqrt{n-m}+1)$
batches.

Crucially, neither the $D^2$ cells nor the $D$ individual row
lengths are stored per batch. Any partition of size at most $n$
has at most $\sqrt{2n}$ different positive row lengths, since
$t$ distinct lengths require at least $t(t+1)/2$ boxes. Retain the
complement as intervals of equal lengths, including the padding
run. Put $R=\lceil\sqrt{2n}\rceil+2$. Every stage in one batch
costs $\widetilde O(R+B)$ by the following explicit changes.

* At entry, cumulative row counts and cumulative cell counts of
  each run give ranks for all simultaneous row queries and all
  row-major start codes. Within the selected run a quotient and
  remainder give the cell. A column query is the weighted count
  of runs having length at least the threshold, with multiplicity
  equal to the run length in **rows**.
* For guessed deletions, stable sorting by row and time gives
  occurrence ranks. A lookup of the starting length for each
  such row gives its successive crossed columns. Discard crossings
  past zero. For a column query at a prefix, subtract the count of
  earlier crossings of that column from the starting height. This
  is exactly the height after clipping and sorting. Binary search
  on this monotone height recovers any requested row. For the
  actual update, split runs at the at most $B$ selected rows by
  sorting the row boundaries. Decrement, sort and coalesce lengths.
  Store the new compressed diagram once per batch. On illegal
  branches flag any overflow of the public array and keep the old
  records for reversal.
* The conditional walk uses dyadic shells of distances to a corner.
  The number of shells is logarithmic in $D$. Only the selected
  rows and columns need queries, regardless of a run's length.
  Rank and select of earlier deleted start codes use the same
  batch-start runs and the dyadic time joins of the rectangular
  sampler. Failed outer attempts use the same compressed
  read-only probes, also inside their local amplifications.
  This accounts for both directions of every query.

The batch counts and record lengths give
$\widetilde O(\sqrt n(1+\sqrt{n-m})+n)=\widetilde O(n)$
including the single initial and final conversions. A coherent
$m$ can use a public cap on batches and slots, followed by one
compaction. All bits for numbers up to $D^2$ still have logarithmic
length. The conditional-tape comparison and gate precision bounds
of the path proof apply uniformly. The input prefixes $P,Q$,
and hence $\mu$, remain recoverable from the first $m$ labels.
They make the error bound a maximum over starting labels even
when the input is entangled. This proves (1) at the level of an
analytic circuit construction.

## 4. Consequences and the unsolved part

The reflection $I-2W_{m,n}W_{m,n}^\dagger$ can be implemented by
undoing the preparation, phasing the legal zero-work source,
then restoring it. Include the entire initialized work space in
the source check. A clean isometry error $\delta$ changes its
range projector by at most $2\delta$. On permutation inputs in
Fourier coordinates this tests exactly whether *all* letters above
$m$ are fixed. Binary search with the nested reflections reads the
last moved letter in $\widetilde O(n)$ gates. For a controlled
reflection, control just the middle source phase.

A transform on the raw prefix subgroup now costs
$F(m,\epsilon/2)+\widetilde O(n)$, uniformly on its whole span.
For example the [banded proposal](../routing/band-grid.md) gives a
quasilinear bound for $m\le n^{2/3-\delta}$ at any fixed
$0<\delta<2/3$, by choosing its exponent overhead sufficiently small.
The image need not have small rows or small columns. The states of
the prefix subgroup are a restricted set of **inputs**.

For $m=n-1$ this circuit prepares just the distinguished coset
branch of one induction step. The other $n-1$ branches, with
coherent erasure of their labels, are still needed. In particular
using $m=n$ in (1) gives the identity. It cannot supply a Fourier
transform of an arbitrary raw permutation. The [fixed parity
reduction](../reductions/mask-phase.md) specifies a different reflection that
would suffice for this.

[Independent tests](../../../tests/test_fourier_extension.py) compare every
column in (2) with dense Fourier conjugation, compose the maps through
intermediate sizes, and check the reflections. The growth generator
and local laws have [separate checks](../../../tests/test_plancherel_path.py).

## 5. Why many simultaneous equality tests do not immediately give parity

The [stronger shape-based bound](../reductions/mask-phase.md#7-linear-calls-even-for-arbitrarily-long-simultaneous-equality-tests)
gives a linear query lower bound, including free gates within
each Young shape. Here is a separate argument using only point
assignments and the Boolean cube.

Consider a black-box model with a hidden permutation $g$.
Allow one coherent query to test any prescribed assignments
$g(i_1)=j_1,\ldots,g(i_h)=j_h$ *in conjunction*. The assignments
can be in superposition, uncomputation is allowed, and all operations
on the query workspace independent of $g$ are free. This grants
arbitrary relabelings of the terminal-interval test in §4.
It does not grant arbitrary operations on the Young coordinates
of the hidden state. For the alternating-mask phase of
[the parity reduction](../reductions/mask-phase.md), even in this larger family
of conjunctions the query costs satisfy
$$
              \sum_t\sqrt{\min(h_t,b)}=\Omega(b),
                     \qquad b=\lfloor n/2\rfloor,              \tag{6}
$$
where $h_t$ caps the number of assignments at call $t$.
In particular $\Omega(\sqrt n)$ calls are needed without a size cap.

Take permutations swapping the $i$th disjoint consecutive pair
according to a hidden bit $s_i$, fixing any leftover point. The
desired sign is $(-1)^{b-|s|}$. Each fixed query predicate is empty
or specifies a subcube by fixing $l\le\min(h_t,b)$ bits. Compare
the algorithm simultaneously on the $2^b$ inputs by adjoining a
formal uniform hidden register. Use the adjacency matrix of the
$b$-cube on that register as the progress observable. Its norm
and starting expectation are $b$. The ideal phase ends with
expectation $-b$ on the uniform signed vector, with clean work.
An operator error $\epsilon$ changes this by at most $2b\epsilon$.

For a fixed query the crossing part of the adjacency matrix consists
of disjoint stars. Each inside vertex has $l$ neighbors outside,
and each outside vertex has at most one neighbor inside. Its norm
is $\sqrt l$ (zero for an empty or constant predicate). Conjugating
by the query phase changes just these edges by a factor of $-1$.
The progress change is therefore at most $2\sqrt l$, also for
a bit oracle by diagonalizing its target in the Hadamard basis.
A coherent selector takes the maximum of these norms. Telescoping
proves (6). This argument is for clean phase synthesis with all
other hidden-register operations excluded. It gives no circuit
lower bound on the actual Fourier-side phase or the QFT.
