# Removing two marked boxes with a rectangular Hahn transform

**Follow-up.** The [asymmetric construction](box-balanced.md)
keeps the predecessor and copy Gram bound from §§2–3 and replaces
the full Schur transforms. Its bound is near-linear for balanced
rectangles. The cost in (1) below belongs to the earlier circuit.

15 December 2026. Put $A=(r^p)$, $\rho=(r+1,r^{p-1})$,
$m=2(pr+1)$. Take all four margins of the
[crossed transform](../recoupling/square-recoupling.md) equal to $\rho$.
Use compact row lists and the real copy gauge defined below.
For public caps $M\ge m$ and $P\ge p$ the circuit bound derived here is
$$
                  \boxed{\widetilde O(MP^6+P^{11})}.            \tag{1}
$$
Tildes hide logarithms of the caps and inverse error. This beats
$M^{3/2}$ for $P=O(M^{1/12-\delta})$ with fixed $0<\delta<1/12$,
and is near-linear for polylogarithmic height. Both dimensions
can grow. For comparable $p,r$ the cost is poor. The separate
[width-one construction](box-hook.md) handles arbitrary height.

The idea is to expose the two extra boxes after Schur transforms,
then use the [exterior Hahn transform](../recoupling/crossed-hahn.md) to
erase the pair of rectangular carrier states. This is an analytic
circuit derivation with component tests. It has not been compiled
end to end.

## 1. A coherent change from corner labels to Schur coordinates

Write $Q_\lambda(d)$ for the polynomial unitary-group module,
$[\lambda]$ for its Specht partner and $\Delta_\lambda=d_\lambda/|\lambda|!$.
Use compatible real Schur–Weyl identifications. Select the unit
highest vector on each outer edge, a first coordinate times a
determinant. Let $v_{T,x}$ be the embedding of the two highest
vectors into $Q_T(2p)$ along copy $x$ in the direct-sum restriction
to $U(p)\times U(p)$. There is a clean isometry
$$
 {\cal C}_\rho: |i\rangle\longmapsto
   \sum_{T,x,y} K_{(T,x,y),i}|T\rangle|v_{T,x}\rangle|v_{T,y}\rangle .
                                                               \tag{2}
$$
Here $i$ is the input of four corners. The construction also
works with all four margins $A$, with one line per allowed total.

1. Split each external highest vector by its tensor-product
   coupling between the incident corners. Each corner $\tau$
   receives a row and a column $Q_\tau(p)$ register. Supply
   the normalized pair of equal Specht indices
   $\Phi_\tau=\sum_s |s,s\rangle/\sqrt{d_\tau}$. Run both
   inverse Schur transforms, consuming both copies of the shape.
2. Tag each alphabet by its block, and uniformly shuffle paired
   slots among the $m!/\prod_\tau |\tau|!$ colour placements,
   preserving order within colours. Recover the shuffle and
   corner lengths from the alphabet tags and clear them. The
   paired words at each corner were invariant under simultaneous
   slot permutations. The result is invariant on all slots.
3. Apply full Schur transforms in dimension $2p$ on both sides.
   Invariance forces equal shapes and the single paired Specht
   vector $\Phi_T$. Clear the duplicate shape and undo preparation
   of $\Phi_T$ controlled on $T$.

For normalization, pair the symmetric tensor with $Z^{\otimes m}$
and divide by $\sqrt{m!}$. The sum in one paired Specht vector
gives $\sqrt{d_\tau}$ times the Schur matrix coefficient.
The uniform colour sum contributes the square root of its size.
Thus the input polynomial has multiplier $\sqrt{\prod\Delta_\tau}$
and the output multiplier $\sqrt{\Delta_T}$. The
[normalized trace identity, §2](../recoupling/crossed-hahn.md) now gives
(2). No postselection on slot symmetry is involved.

In particular we can prepare the following pair on any rectangular
total $\nu$:
$$
           |\nu\rangle|0,0\rangle\longmapsto
               |\nu\rangle|v_\nu,v_\nu\rangle .                 \tag{3}
$$
Apply inverse rectangular Hahn to a working copy of $\nu$, then
apply $\mathcal C_A$ and clear the recovered duplicate shape.
Use the rectangular corner signs of the Hahn note. An overall
sign of the line cancels in the pair.

## 2. A common predecessor for both copies

Use the [two-step label theorem](box-channels.md). Pad $T$
to $2p$ rows and write
$$
 \delta_i=T_{p+i},\qquad \lambda_i=r-\delta_{p+1-i},
 \qquad \gamma_i=T_i-r.
$$
For $\delta_1\le r$ put $\nu=(r+\lambda,\delta)$, adding $r$
to every top part. Then $\nu_i+\nu_{2p+1-i}=2r$, so this is
a summand of $A$ times $A$. The paths from $\nu$ to $T$ add
$\gamma/\lambda$ in the top half. Their count $k$ is exactly
$c^T_{\rho,\rho}=1$ or $2$. When $\delta_1=r+1$, subtract one box
in each of rows $p,p+1$ of $T$. Those rows of $\nu$ are then
both $r$. This again gives a rectangular predecessor, with the
unique growth order $p$ then $p+1$.

Use the two rectangle blocks $A,B$ of shape $(r^p)$ and letters
$x,y$ in order $A,B,x,y$. Work on the multiplicity space of the
two rectangles restricted from $[T]$, suppressing their carriers.
Let $E$ be the $k$-dimensional space coupling $A,B$ to this $\nu$
and following the singleton paths. Let $C$ be the $k$-dimensional
space coupling $A,x$ and $B,y$ separately to $\rho$, and then to
$T$, with the middle groups permuted as needed. Write $W$ for
the overlap from the path basis of $E$ to any real orthonormal
basis of $C$.

### A uniform principal-angle bound

Let $L=p+r$, $c=r-p$, and put
$$
 X=2P_{Ax}-I,\qquad X'=2P_{Bx}-I,\qquad Y=2P_{By}-I ,
$$
where $P_{Ax}$ selects $\rho$ in $A$ times $x$, and likewise for
the others. The commuting projectors $P_{Ax},P_{By}$ have product
the projector onto $C$. The only addable contents of $A$ are
$r,-p$. Hence $X=(2J_A(x)-cI)/L$ for
$J_A(x)=\sum_{a\in A}(a\,x)$. On the complete path space
allowing all rectangular predecessors,
$$
 D=(X+X')/2=(J_{A+B}(x)-cI)/L,\quad N=(X-X')/2,\quad
 DN+ND=0,\quad N^2=I-D^2 .
$$
$D$ is diagonal by the Young content rule. $N$ preserves the
penultimate shape $U$ since its permutations fix $y$. At fixed
$U$ each possible content determines at most one path, by
distinct removable contents and multiplicity one for two
rectangles. Thus a nonzero eigenvalue couples under $N$ only
to its opposite if present.

On a selected path write $c_x,c_y$ for the two contents.
Put $d=c_x-c>0$, $b=c_x+c_y-2c$, $D_0=\operatorname{diag}(d/L)$.
Let $S$ be the last swap restricted to $E$. Its diagonal is
$1/(c_y-c_x)$, and its off-diagonal is positive in the
Young convention. The exact Gram matrix is
$$
 4G=4W^\dagger W
   =(I+D_0)(I+S D_0 S)-(I-D_0^2)S/b .                         \tag{4}
$$
Indeed $Y=(x\,y)X'(x\,y)$. In the compression of $(I+X)(I+Y)$
a single $N$ takes the path away from its predecessor, which
the swap preserves. For two occurrences, the alternative
predecessor replaces subtraction in top row $i$ of $U$ by
subtraction in row $2p+1-i$, to restore the rectangle pair
sums. Its first content is $2c-c_x$. Distinct top-first paths
have different alternative predecessors since they change
different row pairs. Thus only the diagonal of the intervening
swap survives, giving $1/(c_y-(2c-c_x))=1/b$. The squared
magnitude of the off-block coefficient is $1-d^2/L^2$,
including zero when the alternative is absent. This gives (4).

Normally the two shifted contents are positive distinct integers,
so $b\ge3$. Both factors of the first product have least singular
value at least one. The correction has norm at most $1/3$.
At the boundary $d=b=1$ and $S=-1$, so it adds a positive term.
As $G$ is a compression of a projector,
$$
                       \boxed{I/6\le G\le I}.                  \tag{5}
$$
Choose the orthonormalization of the projected paths by the
positive polar factor $W G^{-1/2}$ on each side. This is a
single copy gauge at fixed $T$, independent of the input corners.

## 3. From overlaps to actual CG amplitudes

Append $e_1,e_{p+1}$ to $v_\nu$, one unit vector from each
alphabet. Apply two fundamental Clebsch–Gordan (CG) transforms
in dimension $2p$. On obtaining $T$ the carrier automatically
belongs to the required highest-vector space by block equivariance.
For a specified path the coefficient is the corresponding column of
$$
              \sqrt f\,W,\qquad
              f=\frac{\Delta_T\Delta_A^2}{\Delta_\nu\Delta_\rho^2}.
                                                               \tag{6}
$$
In the polar gauge this becomes $\sqrt f\,G^{1/2}$.

For a normalization check, average the overlap over a Specht
index of $\nu$ embedded along the path. Put $a=pr$. There are
$\binom{2a}a$ contributing alphabet placements on the first
$2a$ slots. The two direct-sum projections of
[the Hahn proof, §2](../recoupling/crossed-hahn.md) contribute
$\sqrt{\Delta_\nu/\Delta_A^2}$ and $\sqrt{\Delta_T/\Delta_\rho^2}$.
Their remaining normalized Specht trace is $d_A^2 W/d_\nu$.
In dimension $p$ both $Q_A\otimes\mathbb C^p\to Q_\rho$ maps
are determinant twists and any common real sign squares away.
Multiplication gives (6). The Schur transforms and the two CG
steps use the same real branching conventions. Changing a path
sign conjugates (4) by the corresponding diagonal sign.

The hook formula gives $\Delta_A/\Delta_\rho=L/p$. At each
addition to row $i$ let $z_j$ be the current parts shifted
by $2p-j$. Then
$$
 \frac{\Delta_{\rm new}}{\Delta_{\rm old}}
  =\frac1{z_i+1}\prod_{j\ne i}\left(1+\frac1{z_i-z_j}\right)
  \ge\frac1{i(z_i+1)}\ge\frac1{6pL}.
$$
The factors for $j<i$ telescope from below because the addition
is legal. Also $i\le 2p$ and $z_i+1\le 2L+1\le3L$.
Thus $f\ge1/(36p^4)$, independently of the width.

## 4. Clean amplification, one register at a time

Describe the inverse decoder, preparing the two physical registers
from $T$ and the two copy labels.

1. Compute $\nu$, use (3) to prepare its pair and prepare a
   second pair as a catalyst for reflections. Keep the outer $T$.
2. On one side compare the requested path to the two CG outcomes.
   On equality and total $T$, erase the duplicate outcome, then
   project the remaining path onto the uniform state of the $k$
   legal paths. Implement this by unitary success flags. The good
   block in the polar gauge is $B=\sqrt{f/k}\,G^{1/2}$, with no
   path record left over.
3. Its least singular value is at least $1/(\sqrt{432}\,P^2)$.
   Put $j=32P^2$ and $a_0=\sin(\pi/(4j+2))$. Before step 2 apply
   the contraction $a_0 B^{-1}$ to the copy label using another
   flag. This is a matrix of size at most two. In size two use
   $G^{1/2}=(G+\sqrt{\det G}\,I)/
   \sqrt{\operatorname{tr}G+2\sqrt{\det G}}$ and the usual
   unitary dilation of a positive contraction. The contraction
   norm stays bounded away from one. The combined successful map
   is $a_0$ times an isometry on every branch. With the positive
   amplitude convention, $j$ ordinary amplitude-amplification
   iterations give amplitude one. No flag is measured.
4. The input reflection must test the rectangular carrier. Hold
   one spare $v_\nu$ fixed. Inverse (3), a zero reflection and
   forward (3) on the moving register and that spare reflect
   about $v_\nu\otimes v_\nu$. On an arbitrary moving state
   tensored with the fixed spare this is precisely the required
   single-register reflection and returns the spare. Include the
   other clean flags and legal label range in the test.
5. Repeat on the other side using the same spare. Undo the spare
   pair and clear $\nu$ and path metadata using $T$.

The two conversions together cost $O(P^2)$ calls to (3). Requiring
both marked projections to succeed simultaneously would lose
another factor $P^2$. Run the inverse of this entire preparation
after (2) to obtain the crossed transform. Conversion to any other
prescribed copy gauge is a separate operation.

## 5. Gate accounting for the embeddings

We use the [fundamental CG and Schur circuits of Bacon, Chuang
and Harrow](https://arxiv.org/pdf/quant-ph/0601001) with the
$\widetilde O(d^4)$ per-letter bound for alphabet size $d$
given in [Burchardt et al., p. 30](https://arxiv.org/pdf/2509.22640#page=30).
All ranks are at most $2P$. Only the sequential construction is
needed. Padded slots, fixed-length masks, reversible sorting for
the four-colour shuffle, and CG paths on Gelfand–Tsetlin (GT)
patterns fit within $\widetilde O(MP^4)$. More explicitly:

* Prepare a uniform four-colour word by drawing from remaining
  counts at each step with square-root amplitudes. Stable
  sorting or its inverse routes the paired letters. Both tagged
  and sorted descriptions determine the placements once the
  colours are included. Reversible compute, swap and erase
  removes the sorting tape.
* For a uniform Specht vector, remove a box with probabilities
  $d_{\lambda-e_i}/d_\lambda$ until empty, then copy the path.
  The probabilities telescope. The hook ratios involve $O(P)$
  factors with $O(\log M)$ bits each and can be recomputed
  from the current shape. For example each removal probability
  is $(z_i/|\lambda|)\prod_{j\ne i}(1-1/(z_i-z_j))$.
  Compute them all to common fixed precision and use prefix
  sums for the preparation. Exact products per probability take
  $\widetilde O(P^3)$ gates even with schoolbook arithmetic.
  Mask illegal rows. Exact positive probabilities can be compared
  or divided before rounding, and using absolute errors followed
  by square roots costs at most square-root loss in precision.
  In fact each legal probability is at least $1/(2PM)$ by the
  same telescoping estimate as in §3. This fits the word cost.
* For the unitary-group part, a rectangular splitting
  $Q_A\to Q_\kappa\otimes Q_\xi$ is the normalized entangled
  pair of a representation and its determinant-twisted dual.
  Prepare a uniform GT pattern in $Q_\kappa(p)$, copy it,
  and dualize the copy. At every rank dualization reverses
  and subtracts the row from $r$. In the positive simple-root
  GT convention sign by the parity of the sum of the deficits
  of all row sums from the highest pattern. Each simple-root
  lowering changes that parity, implementing the minus sign of
  the dual Lie action. Equivalently the dual basis has the same
  interlacing labels after reflection, and the connected GT
  raising graph fixes relative signs. The highest-first
  coefficient is positive as required in (3).
* For a marked splitting $Q_\rho\to Q_\kappa\otimes Q_\xi$,
  start with the same twisted-dual pair, append the first
  coordinate, and couple the dual register with it by a
  fundamental CG transform, selecting $\xi$. Negative last
  parts are handled by adding a common determinant shift of
  one throughout that coupling. The success probability is
  $\dim Q_\xi/(p\,\dim Q_\kappa)$ by partial trace of the
  equivariant projector. It is at least $1/p^2$ by duality,
  since the twisted dual of $\kappa$ occurs in
  $Q_\xi\otimes(\mathbb C^p)^*$. The probability is independent
  of the incoming coordinate by Schur's lemma. Compute it by
  Weyl ratios, attenuate to a common amplitude as in §4 and
  use $O(P)$ iterations. This defines the incident LR signs
  and uses the same split at every occurrence of a given ordered
  pair. For empty factors take the identity phase. Such factors
  occur in matched equal pairs in this four-margin family.

### Uniform GT patterns without a width-sized loop

For the next GT row of length $h$, shifted coordinates $x_i$
lie in disjoint, ordered integer intervals
$[a_i,b_i]=[\lambda_{i+1}+h-i,\lambda_i+h-i]$. The number of
completions below it is the Weyl dimension
$\det[\binom{x_i}{h-j}]_{i,j=1}^h$. Clipping individual intervals
to test any partial binary prefix, the sum of completion counts is
$$
          \det\left[\binom{b_i+1}{h-j+1}
                       -\binom{a_i}{h-j+1}\right]_{i,j=1}^h .
$$
This follows by multilinearity and telescoping. Use ratios for
successive binary splits and uncompute each count. Nonempty
intervals give positive leading principal minors since the
binomial columns there have consecutive degrees with a common
falling factorial and a remaining Vandermonde. Indeed $x_i\ge h-i$.
Empty intervals have mass zero. Fraction-free elimination needs
$O(P^3)$ arithmetic operations on minors of $O(P^2\log(M+2))$
bits by the determinant expansion. The binomial tables fit the
same budget. Schoolbook multiplication and division and
$\widetilde O(P^2)$ binary choices give
$\widetilde O(P^9)$ gates per uniform pattern. In particular
no oracle for an exponentially large list of patterns is used.

### Total cost and error

Thus (2) costs $\widetilde O(MP^4+P^{10})$ for marked margins
and $\widetilde O(MP^4+P^9)$ for rectangles. The elementary Hahn
circuit in (3) costs $\widetilde O(M)$ on top of this.
The $O(P^2)$ calls in §4 give (1). The hook-ratio products,
two-dimensional matrix functions, state-preparation angles and
syntheses use exact integer counts where indicated and a working
precision logarithmic in $(M+2)/\epsilon$ for normalized
amplitudes. For interval splits one can round a rational probability
to absolute accuracy before taking square roots. Use twice the
desired bit count there. Treat zero masses and singleton paths
exactly. Bound all elementary implementation errors by
$\epsilon/\operatorname{poly}(M+P)$ with a sufficiently large
fixed power and telescope the entire scheduled circuit, including
all inverse calls and amplified reflections. A preparation
isometry with clean error $\eta$ changes its conjugated projector
by at most $2\eta$ on the corresponding full subspace. This
matters for the catalyst, where the moving register need not
already equal the seed. No accuracy is inferred merely from
entrywise agreement of the crossed matrix.

The [reference](../../../experiments/box_decoder.py) and
[tests](../../../tests/test_box_decoder.py) check (4) against explicit
signed Specht subductions, the boundary paths, density ratios,
uniform amplification and exact clipped GT masses. They also
test (6) independently on the physical tensor words for
$(p,r)=(2,1),(3,1),(2,2)$. Starting from two products of
determinant tensors, project onto $\nu$ by the sum of all old
transpositions, then onto each addition by its Jucys–Murphy
element. The central spectrum is checked to be simple on the
rectangle products in these examples. The two-path cross term
uses the actual swap of the final two letters, divided by its
Young off-diagonal entry. This tests the scaled Gram matrix
before choosing a copy gauge. The tests do not simulate the
full Schur and amplification network. The
[auxiliary polynomial closure](box-closure.md) is a different
factorization. Its two-mark polar maps would require separate
cost bounds to improve the balanced case.
