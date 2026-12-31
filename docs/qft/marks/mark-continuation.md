# Fixed external diagrams without a factorial copy calculation

Consider the ordinary crossed transform $X$ of
[mark transport](mark-transport.md). On the two axes the pairs are
$(A+\eta,A)$ and $(A+\theta,A)$, where $A=(r^p)$ and both added
diagrams have size $k$ and at most $p$ rows. Put $L=p+r$,
$c=r-p$ and $m=2pr+k$.

**Proposed bound.** With the explicit copy convention of §5 the
fixed-margin cost, including the two copy changes, is
$$
  \boxed{\widetilde O\big((k+1)^{O(1)}p(L+k)\big).}              \tag{1}
$$
It is quasilinear in $m$ for $p=O(r)$ and polylogarithmic $k$.
The convention changes from the [dense real pivots](mark-transport.md#6-recovering-ordinary-external-types-and-lr-copies).
The new labels are individual skew words. Their states can be complex.
There is no enumeration, rank computation or search through copies.

The old local polar $V_k$ treats the full external power efficiently
but mixes the mark types. Two changes solve different problems.

1. Deform the height of the two rectangles. This constructs a **real**
   intertwiner between the top words with their usual $S_k$ action
   and the legal space of all marks. The resulting change relative
   to $V_k$ needs only $\widetilde O(\operatorname{poly}(k+1))$ gates.
2. Resolve prescribed types and copies on ordinary skew words by
   a singleton recurrence. This part works on **any** skew diagram.
   The long base enters by its row data and diagonal phases.

Both operations take place with endpoints available. The large
physical transfers in the earlier construction stay unchanged.
The case $k=0$ is the [rectangular circuit](../recoupling/crossed-hahn.md).
Take $k\ge 1$ below.

## 1. A continuous height with fixed names for every path

Write $T=(r+\gamma,D_r\lambda)$ where
$D_r\lambda=(r-\lambda_p,\ldots,r-\lambda_1)$, with
$\lambda\subseteq A$, $\lambda\subseteq\gamma$ and
$|\gamma/\lambda|=k$. Use the signed words of
[the auxiliary model](mark-transport.md#6-recovering-ordinary-external-types-and-lr-copies).
Name each box of $\gamma/\lambda$ by its position and write
$z=p+\operatorname{ct}(\square)\ge1$. A path starts at some
$\nu_\mu=(r+\mu,D_r\mu)$ with
$\lambda\subseteq\mu\subseteq\gamma$ and $\mu\subseteq A$.
Its letters above the seam are the additions from $\mu$ to
$\gamma$ and have shifted contents $+z$. Below the seam they
remove from $\mu$ to $\lambda$ with shifted contents $-z$.
Interleave the two orders freely. The two halves of the skew
interval occupy disjoint rows and columns of $T/\nu_\mu$.
The signs and contents suffice, since occurrences on one diagonal
have a forced order. For the same reason the two end shapes and
the nonempty row intervals suffice for checking legality in
polynomially many operations on $k$ short records.

Adjoin $t$ zero rows to $\lambda,\gamma$ and increase the rectangle
height to $p+t$. At every nonnegative integer $t$ the **same words**
occur. Their shifted contents are now $d_i(t)=\pm(z_i+t)$.
Write $\ell=L+t$. Use the Young swaps $S_i(t)$ with diagonal
$1/(d_{i+1}(t)-d_i(t))$ and positive swapped coefficient, and
normalized JM operators $B_i(t)=H_i(t)/\ell$ given by
$$
 \begin{aligned}
 B_1(w,w)&=(1+d_1(t)/\ell)/2,\\
 B_1(\bar w,w)&=\tfrac12\sqrt{1-(d_1(t)/\ell)^2},\\
 B_{i+1}&=S_i B_i S_i+S_i/\ell .
 \end{aligned}                                                   \tag{2}
$$
Here $\bar w$ flips the first sign. Its term is absent at $z_1=L$.
The absolute first content can never exceed $L$ at zero height
shift because the first upper box adds to a subdiagram of $A$.
These formulas extend continuously to all real $t\ge0$ including
the limit $t=\infty$. Same-sign gaps stay constant and opposite
gaps have magnitude at least two.

The subtlety for $k>L$ is that an already illegal branch can have
further nonzero eigenvalues. For integer $t$ the $B_i$ commute and
the swaps represent $S_k$. Let $P_0=I$. After all previous steps are
legal the next addition to the first rectangle either starts a
forbidden new row with $B_i=0$, or has $B_i=1+x/\ell$ for
$$
 x\in X_i=\{-\min(p-1,i-1),\ldots,i-1\}.
$$
Even at padded height legal additions are confined to $\gamma$,
since the marked diagram must fit inside the final $T$ at that height.
Thus positive values are at least $1/i$. Define
$$
 P_i=P_{i-1}\left(I-\prod_{x\in X_i}
                  \left(I-\frac{B_i}{1+x/\ell}\right)\right).
$$
For integer padding these are the successive legal projections.
The identities for commutation, Coxeter relations, projections,
the annihilator
$P_{i-1} B_i\prod_{x\in X_i}(B_i-(1+x/\ell)I)=0$,
and commutation of $P=P_k$ with every $S_i$ are identities of
algebraic functions of $t$. They hold on the whole interval.
Indeed a nonzero algebraic function has only finitely many zeros
on its regular branch, by the constant term of its minimal
polynomial. All denominators above stay nonzero. Symmetry and
the annihilator therefore give the same gap on the legal prefix
for nonintegral $t$.

At infinity $B_1$ tests positive sign. The opposite-sign swaps
are plain exchanges and the recurrence makes $B_i$ the test of
positive sign at position $i$. Thus $P(\infty)$ picks exactly
the all-top words. The swaps there are the ordinary generators on
$[\gamma/\lambda]$. The rank of $P$ is constant by continuity.

## 2. Transport that actually respects the marks

Merely taking the polar from one legal subspace to the next can
rotate different external types together. A small example appears
in §6. Instead, between successive heights $s,t$ take the polar
from $P(s)$ to $P(t)$ of
$$
 D_{t,s}=P(t)\left(\frac1{k!}\sum_{\pi\in S_k}
          S_\pi(t) S_\pi(s)^\dagger\right)P(s).                 \tag{3}
$$
Left translation in the average gives
$S_\pi(t)D_{t,s}=D_{t,s}S_\pi(s)$ for every $\pi$.
This passes to the polar whenever (3) has full rank on the source.

A mesh with only polynomially many intervals suffices **independently
of $p,r$**. Merge the inverse images of the uniform $N$-interval
meshes of the two variables
$$
             v=1/(1+t),\qquad w=\sqrt{L/(L+t)} .
$$
These heights are rational or infinite. Between neighbors both
variables change by at most $1/N$. Put $\delta=1/N$. The absolute
diagonal of an opposite-sign swap is $v/(2+(z_i+z_{i+1}-2)v)$.
It is at most $1/2$ with derivative at most $1/2$ in $v$.
The two-dimensional blocks give $\|\Delta S_i\|\le 2\delta$.
For $B_1$ the angle $\arccos(1-(1-z_1/L)w^2)$ has derivative of
magnitude at most two. Thus $\|\Delta B_1\|\le2\delta$.
Using $\|B_i\|\le 1+(i-1)/L$ and $\ell^{-1}=w^2/L$ in (2) gives
$\max_i\|\Delta B_i\|\le 10 k^2\delta$.

Every rejected joint eigenvector at $t$ has a first failed test,
hence some $B_i(t)=0$. If $Q_i(t)$ is the kernel projection, then
$$
 \|Q_i(t)P(s)\|
 \le k\|B_i(t)-B_i(s)\|
$$
by applying $B_i(s)^{-1}$ on $P(s)$ only. The rejected projector
is bounded by the union of those commuting kernels. Consequently
$\|(I-P(t))P(s)\|\le10k^4\delta$. Also a permutation uses at most
$\binom k2$ adjacent swaps. The average in (3) differs from the
identity by at most $k^2\delta$ in operator norm. In particular
$$
 \|D_{t,s}-P(s)\|\le11k^4/N,\qquad
       \sigma_{\min}(D_{t,s}|_{P(s)})\ge 3/4
       \quad\text{for }N=48k^4 .
$$
This conservative mesh is just for a proof. Fix it as part of the
copy convention. Composing the polars in decreasing height order
defines an isometry $W:[\gamma/\lambda]\to P(0)$ satisfying
$$
        S_i(0)W=W S_i^{\rm skew}.                               \tag{4}
$$

## 3. Gate implementation in the auxiliary space

The polynomial for $P_i$ in §1 serves only to prove identities.
To implement a block of $P$ multiply bounded spectral filters of
the $B_i$ that are small at zero and close to one above $1/k$.
Expand (2) into a conjugate of $B_1$ and at most $k-1$ conjugated
swaps. The first projection is a direct two-word calculation, so
linear combination of unitaries gives scale at most $1+k$.
Every generator uses word arithmetic on $k$ registers. A bounded
even filter at this scale costs polynomially many operations in
$k$ and logarithmic precision by
[singular value transformation](https://arxiv.org/abs/1806.01838).
For instance $1-(1-x^2)^h$ with
$h=O(k^2(k+1)^2\log(k/\delta_0))$ suffices for scaled argument $x$.
On a rejected joint eigenvector at least one filter sees zero.
On an accepted one all see the promised gap. This gives operator
error $O(\delta_0)$ without a gap assumption on other eigenvalues.

Prepare a uniform permutation by independent insertion ranks,
carry out the two controlled swap words and undo the preparation.
Its zero block is exactly the average before synthesis errors.
Take the polar of (3) with a cutoff $1/2$ by singular vector
transformation. The zero singular subspace plays no role. All
predicates and products for a step are built directly, so no earlier
step is called by a later polar.

To use (4) with the [physical transfer](mark-transport.md#4-two-independent-top-words-one-common-physical-path)
we also need $V_k^\dagger$ in the auxiliary model. It is efficient
for a different reason. At $t=0$ reverse one local polar at a time
on the signed prefix. In forward order the source is $P_{j-1}$
with the $j$th sign positive and the remaining suffix fixed and
positive. This sign commutes with all previous tests. Earlier
positive letters need no sign restriction after their transfers.
In this space the block is
$$
 \sqrt{B_j}\,\iota_+\,(1+Z_+/L)^{-1/2},
$$
where $Z_+$ reads the positive shifted content, and the destination
is $P_j$. This is exactly the [local matrix](mark-transport.md#2-a-matrix-lower-bound-at-each-new-letter),
with singular values in $[1/\sqrt{j+1},1]$. On $P_{j-1}$,
$B_j$ has spectrum in $\{0\}\cup[1/j,1+k]$.
Apply a bounded square root on the gapped
positive band after the valid projection, with scale polynomial
in $k$. For example on $x=B_j/(1+k)$ use the odd series
$x\sum_{l=0}^{h}(1/4)_l(1-x^2)^l/l!$.
Its magnitude is at most $\sqrt{|x|}$ on $[-1,1]$, and the tail
for $x\ge1/(j(1+k))$ is exponentially small in
$h/(j(1+k))^2$ up to polynomial factors. It vanishes at zero.
Thus direct block operations and a polynomial cutoff suffice for
each reversed polar. The suffix separates the predecessor sectors
isometrically. No dense $V_j$ or earlier preparation is required.

It follows that $V_k^\dagger W$ and its inverse act on the top
words at $\widetilde O(\operatorname{poly}(k+1))$ cost after a
single scan to obtain the nonempty intervals. The construction
takes no inverse power of the probability of a whole top path.

## 4. An ordinary copy frame on any skew diagram

Let $\gamma/\lambda$ be any skew diagram of size $k$ with
$M=|\gamma|$ and $b=\ell(\gamma)$ rows. Denote by $C,C_q$ the
ordinary and real Hecke restrictions from type, LR copy and external
tableau into the standard skew paths. Fix the first child's tableau
once. For the other child use a specified standard tableau of each
shape, for example row reading. Choose the Hecke copy orientation
by [positive overlap at those tableaux](../routing/merge-six.md#3-making-all-the-deformed-labels-classical-at-once).
Let $L^\gamma_{\lambda,\theta}$ be the corresponding unitary
[fork changes](../routing/merge-six.md). We construct the unitary
$$
 G_{\gamma/\lambda}=C\left(\bigoplus_\theta
          L^\gamma_{\lambda,\theta}\otimes I_{[\theta]}\right)C_q^\dagger
                                                               \tag{5}
$$
on skew words, directly, with $q=\exp(-\pi g)$.
The formula is independent of the choices of internal ordinary
and deformed copy bases. We then restrict (5) to construct
individual ordinary copies.

Let $y_j$ be the content added to the large shape by the $j$th
step and $\nu$ the preceding shape. In skew path coordinates put
$Y_j=\operatorname{diag}(y_j)$ and
$K_j=\sum_{i<j}(i\,j)$ using **only** the $j$ singleton marks.
All $K_j$ commute. Write $x_j$ for their intrinsic tableau
contents and $\theta'$ for the shape before $x_j$. Use the
[edge phases and stripped connection](../routing/merge-marked.md#2-three-facts-about-changing-a-fork)
$E,\Phi_g$. Start with identity and apply for $j=1,\ldots,k$,
in the order indicated from right to left, the operator
$$
          E_{\theta'}(x_j)^\dagger\,
             \Phi_g(-Y_j,K_j)\,E_\nu(y_j).                     \tag{6}
$$
The leftmost phase is a joint spectral function of $K_1,\ldots,K_j$.
There is no measurement of the intermediate shape.

To check (6), fix the suffix, the total at step $j$, and couple
the first $j-1$ marks to $\theta'$. In the three-group comparison
of $\lambda,\theta',\square$, the left intermediate is $\nu$.
Its cross residue is $-Y_j$ up to a scalar by the total
transposition sum. The other residue is $K_j$. The removed scalar
is constant in the chosen sector, which both residues preserve.
By induction the preceding product has supplied
$L^\nu_{\lambda,\theta'}$ in the left coupling. Multiplication by
$E_\nu(y_j)$ supplies the second left fork. The three-group
identity converts both to the two right forks with the real Hecke
change of association on the input. Removing $E_{\theta'}(x_j)$
leaves $L^{\nu+\square_{y_j}}_{\lambda,\theta}$. In standard skew
coordinates the ordinary right embeddings synthesize the output
and the Hecke right embeddings analyze the input. This proves (5)
by induction. At $j=1$ the two residues strip to the identity
connection and $E_\varnothing(0)=1$.

**Gate cost.** For $g=O(\log((M+2)/\epsilon))$ the cost is
$\widetilde O((b+1)\operatorname{poly}(k+1))$. Row lengths give
the nonempty intervals in one scan. A swap of adjacent skew
letters uses their content difference directly and every
transposition uses $O(k)$ such swaps. The integer spectra of
$K_i$ are in $[-k,k]$. Coherent phase estimation of
$\exp(2\pi i K_i/2^a)$ with $2^a>2k$ reads them exactly given
ideal evolutions. Implement the powers by Hamiltonian simulation
of the transposition sum at scale $O(k)$ and uncompute after
the phase. In $E_\nu(y)$ the sum of
$h(y-u-1)+h(y-u+1)-2h(y-u)$ over the contents $u$ in a row
telescopes to four endpoint terms. This costs a row scan per
mark, including the changes on the shorter prefix.

Here is why even widely separated contents in $Y_j$ cost only
logarithmic precision. In logistic time $z=(1+e^{-\tau})^{-1}$
the generator is $g(-(1-z)Y_j-zK_j)$. Truncate at
$|\tau|\le R=O(\log((1+g)(M+2)/\delta))$ with $O(\delta)$ error
after removing endpoint references. This follows by integrating
the norm difference from each limiting generator over its tail.
The references themselves are diagonal phases or $K_j$ evolutions.
Use the [interaction picture](https://arxiv.org/abs/1805.00675)
of the large diagonal term. Its integrated coefficient is obtained
from $\tau-\log(1+e^\tau)$. A time query uses only reversible
arithmetic, two diagonal phases and the sum of $j-1$ swaps.
Its scale is at most $gk$ and its first derivative is bounded by
$O(gk(1+gM))$.

For clarity, split the interval into $O(1+Rgk)$ pieces with
scale times length below $1/2$. In each, the time-ordered series
truncates to logarithmic degree by its factorial tail. For a
degree $h$ term, prepare $h$ independent uniform time grid points,
sort a copy of them, apply the ordered blocks, then reverse the
sort and preparation. This integrates the piecewise constant
generator, since order statistics give the factor $1/h!$,
including tied grid points where identical factors commute.
A power-of-two grid of polynomial size in $1/\delta,M,k,1+g,R$
suffices by the derivative estimate and Duhamel's inequality.
Only its logarithm is paid. The absolute coefficient sum per
piece is below two. One can use the polar of this constant-scale
block to give the piece cleanly. Divide errors over pieces and
steps. This argument also works for small non-diagonal residues
given by explicit sums, at cost proportional to the chosen
block scale up to logarithms and the cost of a query.

**A fixed convention at arbitrary target precision.** Choose
$g=4\log(M+2)$ once, even for smaller target errors. The
[crystal bound](../routing/merge-six.md#3-making-all-the-deformed-labels-classical-at-once)
gives $\|C_q-C^*\|\le6e_M<1/4$, where $C^*$ is the positive skew
permutation. A copy label is any standard skew word rectifying to
the prescribed tableau of $\theta$. Thus it already specifies a
column of $C^*$ in the fixed-tableau convention. Let $Q_\theta$
project onto that ordinary mark tableau via the joint $K_i$
contents. Restricted to the prescribed columns,
$$
 Q_\theta G_{\gamma/\lambda} C^*_{\rm fixed,\theta}
     = C_{\rm fixed,\theta} L^\gamma_{\lambda,\theta}
       \left((C^q_{\rm fixed,\theta})^\dagger
                              C^*_{\rm fixed,\theta}\right).     \tag{7}
$$
The last factor is positive by orientation and has least singular
value at least $3/4$. Its polar drops out. The source predicate
tests skew legality and rectification by ordinary insertion on
the $k$ entries of the skew reading word. Thus (7) gives the exact
specified copy convention to arbitrary precision, with no
dependence of that convention on $\epsilon$. Labels for $\theta$
can be retained as controls and cleared from ordinary joint JM
readouts or from skew rectification on the respective sides.

## 5. Putting the crossed circuit together

Use the real enlarged crossed map, which transports the external
tableaux as spectators. We specify compact coordinates by the
following isometric embeddings into its domain and range.

* At $T$, use (7) separately for the two prescribed types on
  $\gamma/\lambda$, with the prescribed external tableau fixed.
  Translate the words to top contents and apply $V_k^\dagger W$
  on each. This specifies the inputs to the inverse enlarged
  transform of [mark transport, §§4–5](mark-transport.md#4-two-independent-top-words-one-common-physical-path).
  The two sign choices of the initial rectangular line cancel,
  as in the real auxiliary model.
* At the four corners $a,b,b,d$ with $b=D_r d$, use (7) on $a/d$
  for both types. To identify these words with the bent up steps
  $D_r a\to b$, reverse the path and take complements in $A$
  (integral weights are permitted). This sends the reversed list
  of contents $u$ to $c-u$, so it conjugates generator $i$ to
  $k-i$. Compose with the ordinary longest permutation on the
  $k$ letters to restore the order. This specifies an isometric
  intertwiner even without fixing orientations for separate
  duality lines. Its cost is polynomial in $k$ after a row scan.
  The two unmarked lines use the earlier determinant convention.

Equation (4) and the order correction on the corner side make
both embeddings intertwine the **same** external actions. Therefore
the enlarged inverse maps the chosen fixed-tableau spaces onto
each other. Undo the corner embedding. This is $X^\dagger$ in the
indicated coordinates. If the copy spaces on a particular axis
are represented by dual vectors, use the complex conjugate
embedding on that axis at both ends. Equivalently the two
displayed isometries define the change of coordinates directly
from the original real enlarged map.

Use public size caps, word registers of logarithmic bit length and
reversible arithmetic. Mesh points can be sorted by integer cross
products. Ties give identity steps. Per-stage cutoffs, degrees and
all direct tests are polynomial in $k$ and logarithmic precision.
Use squared local tolerances when passing from compressed to clean
isometry error, and divide the error among the implemented gates
by telescoping. The nesting depth of spectral and polar operations
is bounded independently of $k$. Together with the unchanged
[physical gate estimate](mark-transport.md#7-accounting-and-scope)
this yields (1).

## 6. First failure, repair and scope

The [dense calculation](../../../experiments/mark_continuation.py)
uses a much coarser mesh $N=4$ for the following component checks.
The defect is $\max_i\|S_i(0)W-W S_i^{\rm skew}\|$.
The last column rounds down the smallest observed singular value
of any averaged step on its source.

| $p,r$ | $T$ | Without averaging | With (3) | Minimum |
|---|---|---:|---:|---:|
| $2,2$ | $(5,4,2)$ | 0.03739 | $<2\cdot10^{-15}$ | 0.9695 |
| $3,2$ | $(5,4,3,2,1)$ | 0.04246 | $<2\cdot10^{-15}$ | 0.9724 |
| $2,1$ | $(4,2,1,1)$ | 0.00715 | $<2\cdot10^{-15}$ | 0.9795 |

The second example has two copies for $(2,1)$. The
[tests](../../../tests/test_mark_continuation.py) also compare
integer padding with actual larger diagrams, check commutation
and gaps at fractional heights, and compare the skew recursion
against every Hecke generator on several small spaces. The last
test detects wrong relative tableau phases but cannot detect
arbitrary rotations within a copy space. None of these tests
implements the full finite-precision circuit.

The two-point spectrum for the unchanged rectangle still underlies
the physical transfer. This proof does not imply a low-cost change
to preassigned dense pivots, a physical circuit on unrestricted
permutations or a small cost when $k$ is a constant fraction of
$m$. The separate [scattering argument](../routing/merge-marked-growth.md)
has to track specific fork phases and classical copy identifications.
An arbitrary copy convention cannot replace those rotations in
a single physical scattering gate.
