# A signed flow for all crossing counts of a column spectator

Take $p$ ordinary letters and $k$ marks on each axis, $p\ge k$.
On both ordinary groups impose the alternating representation.
The marked groups, their carriers and the number of matches are
unrestricted. Here is a proposed physical implementation of the
[matched replacement](merge-telescope.md) in this sector.

* The **exact** change in compressed partial-matching coordinates
  is an orthogonalization by degree of a weighted incidence matrix,
  up to twisting the physical input and output by parity. This
  works all the way to $p=k$ and simultaneously for **every** hit.
  One consistent choice of line signs suffices throughout the grid.
* There is a signed differential equation for this unitary starting
  at identity. Its generator is an average of a single edge addition
  minus its adjoint, conjugated by the scaled transposition sum.
  It requires no Fourier or tableau operations.
* For $p\ge 2k$ the proposed cost in the compressed coordinates is
  $$
       \widetilde O\!\left(k(1+k^{3/2}/\sqrt p)^2\right)
                   =\widetilde O(k+k^4/p).                       \tag{1}
  $$
  Conversion and a coherent test of the physical sector add
  $\widetilde O(p+k)$ gates. The result is quasilinear in the
  physical size at $p\ge k^2$ (use the trivial tiny cases directly).
  It costs $\widetilde O(k^2)$ in compressed coordinates at $p=k^2$.
  This distinction matters if the spectator is represented implicitly.

The [local commutator expansion](merge-local-flow.md) removes
the cost of the inner evolution when $k/p$ is sufficiently small.
That improves the quasilinear threshold to $p\ge k^{5/3}$.

The [complete matching construction](merge-limit.md) has a better
bound on that one input orbit, including balanced cuts. The
[absolute-value obstruction](frame-algebraic.md#5-where-the-signs-become-essential)
would require order $k^3$ spectators for constant normalization
of the old raw lift. The method here uses signs and changes the
target to an equivariant operation. It does not synthesize the
ordered interleavings in the old tableau transform.

## 1. Which block the classical arrow selects

Multiply amplitudes by permutation parity on the way in and out.
The ordinary groups now act trivially. Use the normalized
[partial matching basis](frame-algebraic.md) $|y\rangle$, where
$y$ is the set of marked-to-marked edges and its orbit has size
$p!(p)_{k-|y|}$, with falling products. Write $\mathcal X_r$
for the space of matchings of size $r$, $h=k-r$.
A vector in $\mathcal X_r$ consists of two size-$r$ masks and
a permutation of $r$ letters. For the proof, resolve the latter
into ordinary Fourier type $\lambda$. Each axis then carries
$$
 V_{r,\lambda}=\operatorname{Ind}_{S_h\times S_r}^{S_k}
                         (\mathbf1\boxtimes[\lambda]).
$$
This is a multiplicity-free sum of the $\sigma$ with
$\sigma/\lambda$ horizontal. In the original sign sector the
corner $\omega$ is $\lambda^\top$, the other three corners are
columns of lengths $p-h,h,h$, and the marked margins are the
transposes of the induced types.

In original coordinates the desired total $T$ has
$$
                     T^\top=(p+h,\lambda).                      \tag{2}
$$
To see this use a classical permutation with its first $p$
positions decreasing and its small values decreasing in their
order of appearance. The union of those two subsequences is
decreasing, of size $p+h$. Every one of the $p-h$ letters in
their intersection precedes and is smaller than every letter
of the remaining $r$-permutation. In a union of $j+1$ decreasing
subsequences, a chain touching the intersection cannot meet
that permutation. Hence such a union takes at most $p+h$ plus
the best $j$-chain size of the remainder. A union avoiding the
intersection takes at most $2h+r\le p+h$. The first bound is
attained by taking the whole decreasing union and $j$ optimal
chains. Greene's rule gives (2). This covers all admissible
channels by the classical binary factorization.

After the twist, the total block $(p+h,\lambda)$ with ordinary
prefix $(p)$ has skew shape consisting of $h$ separated top
boxes and the straight lower shape $\lambda$. Its two carriers
are equivalent to $V_{r,\lambda}$. Thus all the relevant forks
are lines, even though the carrier dimensions are unbounded.
Mapping between the two descriptions permits phases on those
lines. We check global consistency in §3.

## 2. Orthogonalize by degree

Let $t=p^{-1/2}$. For an input matching $x$ of size $r$ define
$$
 Z_{y,x}(t)=\mathbf1_{x\subseteq y}
     \sqrt{\frac{(p)_{k-|y|}}{(p)_{k-r}}}
  =\mathbf1_{x\subseteq y}\prod_{j=k-|y|}^{k-r-1}
                  \frac{t}{\sqrt{1-jt^2}}.                     \tag{3}
$$
Write $Z_r$ for its rank-$r$ columns. Project orthogonally away
from all lower degrees, then take the isometric polar on **all**
the remaining columns of this rank at once. In symbols,
$$
  B_r=\left(I-\sum_{s<r}U_sU_s^\dagger\right) Z_r,\qquad
  U_r=B_r(B_r^\dagger B_r)^{-1/2},\qquad U=\begin{pmatrix}U_0&\cdots&U_k\end{pmatrix}.
                                                               \tag{4}
$$
The last expression denotes column concatenation. The unit
diagonal triangular matrix (3) makes this nonsingular even at
$t=0$, where $U=I$. These functions are real analytic on an
open interval containing $[0,1/\sqrt k]$.

For integer $p$, the column in (3) is proportional to the uniform
vector on all permutations containing the prescribed edges.
Indeed each physical permutation satisfying those constraints
has the same amplitude. First put the $r$ selected slots last
on both sides, and average over all permutations of the other
$p+h$ slots. Apply two marked shuffles to place the chosen masks.
In the big ordinary Fourier representation, the average projects
onto the prefix $(p+h)$. Thus only totals $(p+k-s,\mu)$ with
$s\le r$ occur. Their skew shape past this prefix consists of
$r-s$ separated top boxes and $\mu$. By Pieri the incoming
$\lambda$ can contribute only for
$$
               \mu\subseteq\lambda,\qquad
                       \lambda/\mu\text{ horizontal}.           \tag{5}
$$
At $s=r$ only $\mu=\lambda$ occurs. This sector has dimension
$\binom kr^2(f^\lambda)^2$ by the separated skew shape, exactly
that of the input block. Triangularity and dimension now show
inductively that (4) takes every $(r,\lambda)$ onto its required
total. All operations commute with both marked actions.

There is also a link to the former
[raw lift](frame-algebraic.md#2-lifting-every-rank-before-the-tableau-correction).
For fixed masks it is the harmonic extension in normalized orbit coordinates
on $r$ active marks and $p+h$ ordinary letters, refined to the
actual orbits. At this coarser level the top-rank projection of
the complete matching into its harmonic space is the positive
extension $E(E^\dagger E)^{-1}$, since $E$ has identity top block.
Our unprojected (3) on a fixed mask is a positive scalar times
the coarse complete matching. Refinement intertwines total types.
Hence $B_r$ agrees with the raw lift up to a positive multiplier
depending only on $r,\lambda$, by centrality of $E^\dagger E$.
The Gram preserves these labels, so $U$ is exactly the polar of
the raw lift. No implementation of either large matrix is needed.

## 3. Why the copy signs really can be matched

Fix real ordinary Pieri embeddings with identical conventions on
the two axes. Before converting back from parity, the $(r,\lambda)$
map $B_r$ is a positive scalar times $J\otimes J$ for a square
invertible real intertwiner $J$ from $V_{r,\lambda}$ to the
skew carrier in §1. Indeed, at the reference masks the Fourier
sum over the fixed-edge permutation projects the straight suffix
onto the specified two tableau indices by real orthogonality.
The Fourier normalization is positive. The stable shuffles on
the left and right independently act on the same inclusion of
that suffix after the prefix $(p+h)$. These are precisely the
columns of $J$ on the two copies of the mask and tableau space.
Invertibility follows from (4) and the dimension count.
The polar therefore acts by the same orthogonal intertwiner
on both factors. On each induced type this gives a real line
sign relative to any two fixed real Pieri conventions.

The parity twist on the input adds a common $(-1)^h$ and changes
the carrier coordinates by identical maps on the two axes.
For detail, take the representative which exchanges the last $h$
ordinary slots with the first $h$ marks in order, and runs the
internal permutation on the other marks. Its parity is $(-1)^h$
times the internal parity. Other masks contribute the product
of the two stable-shuffle signs. Averaging the ordinary slots
with signs before the twist gives uniform averages afterwards.
The internal parity transposes its Fourier shape by identical
signed tableau transpositions on both sides. In the original
incoming frame the two ordinary column couplings also have
identical line signs, whose product is one. The remaining two
inductions are the same real mask transform on each axis.
On output, multiplication by full parity transposes $T$ by a
real change on each index, again identical on the two axes.
Consequently in the original physical frames, with marked
margins $\alpha,\beta$, the coefficient of the required arrow is
$$
                       (-1)^h u_\alpha u_\beta,\quad
                           u_\alpha,u_\beta\in\{1,-1\}.         \tag{6}
$$
The signs may depend on $p,k,r,\omega$. They are consistent
over all compatible pairs for those parameters.

For the signed classical arrow, writing $N(\gamma)=\sum_i(i-1)\gamma_i$,
the sign is $(-1)^{h+N(\alpha)+N(\beta)}$. Indeed
$N(T)=\binom{p+h}2+N(\omega)$ and the first corner contributes
$\binom{p-h}2$. The repeated column signs cancel.
Fix the matched gauges on **both** axes identically by increasing
parent size. All incoming signs have already been fixed. The
ordinary column signs cancel in pairs. The other two have the
form $v_\alpha v_\beta$ on the joins $(1^h),\omega$ with their
respective parents. Choose the outgoing join $(1^p),\alpha\to T$
to have sign $u_\alpha v_\alpha(-1)^{N(\alpha)}$, and likewise
for $\beta$. This makes the matched coefficient exactly (6).
There is no conflict, because this ordered output triple recovers
$p,k,h,\omega$ from its sizes and (2). Empty joins stay identity.
All unspecified signs may be fixed arbitrarily. This proves
existence of a single convention, with no computation of the
signs by the physical circuit. This is a separate choice from
the [long-row circuit](merge-long-row.md). Combining the two
families of cells would require checking shared gauges.

## 4. Differentiating without evaluating a single polar

For $t>0$ put
$$
 D_y=-\frac1t\sum_{j=0}^{k-|y|-1}\frac{1}{1-jt^2}.
$$
The diagonal matrix $D$ is the log derivative of the row weights
$\sqrt{(p)_{k-|y|}}$. Equation (3) gives $\dot Z=DZ-ZD$.
Write $P_r=U_rU_r^\dagger$. For $s>r$, differentiating (4)
or expanding $U_r$ in $Z_0,\ldots,Z_r$ gives
$$
              U_s^\dagger\dot U_r=U_s^\dagger D U_r.
$$
For $s<r$ the sign is reversed by orthogonality.
Within one rank there is **no rotation**. To prove this, let
$F_r=(B_r^\dagger B_r)^{-1/2}$. For every integer $p\ge k$
the Gram is block diagonal in $\lambda$ by (5). Within each
$\lambda$ the marked product action is multiplicity free, so the
Gram is scalar on each fixed pair of types. These identities
extend to the entire interval by real analyticity, since
$t=1/\sqrt p$ accumulates at zero. Thus $F_r$ commutes with
$\dot F_r$. The coefficient of $Z_r$ in $U_r$ is $F_r$, so
$$
 U_r^\dagger \dot U_r
     = U_r^\dagger D U_r-D|_{\mathcal X_r}+F_r^{-1}\dot F_r .
$$
The right side is symmetric and the left side skew symmetric.
Both vanish.

We need one more selection rule for efficient simulation.
Write $U=Z L$ with $L$ upper triangular by degree. By (5),
$U^\dagger Z$ only connects $\lambda$ to subdiagrams $\mu$.
This extends analytically and survives triangular inversion
by transitivity of containment. Hence $L$ has the same support,
with no requirement that the difference remain horizontal.
Now
$$
 U^\dagger\dot U-U^\dagger D U
                   = (U^\dagger Z)(\dot L-DL).
$$
For $s<r$ the left block is $-2U_s^\dagger D U_r$.
The right block vanishes unless $\mu\subseteq\lambda$.
This excludes small gaps between *unrelated* lower shapes.
Within a rank $U_r^\dagger D U_r$ is diagonal in $\lambda$
by the preceding symmetric identity.

## 5. A physical filter

For integral $p$ let $H$ be the total transposition sum minus
$\binom p2 I$, divided by $p$, after the twist. The following
entries on matching $y$ of size $q$ and hole count $b=k-q$
define it for continuous $t$ as well.

* The diagonal is $b-t^2 b(b+1)/2$.
* Swap two marked sources unless both are holes, or exchange one
  used target with one unused target. Each such move has weight
  $t^2$.
* Add a legal edge with coefficient $t\sqrt{1-(b-1)t^2}$.
  Use the transpose for deletion.

Indeed a missing source swapped with an ordinary source can
keep the same matching in $p-b$ ways, and two missing sources
give another $\binom b2$ diagonal swaps. For a specified addition
there is one forward choice and $p-b+1$ reverse choices.
Swapping an occupied source with an ordinary source carrying
a marked target accounts for the target moves.

Writing $c_\lambda$ for the content sum, the eigenvalue of $H$
on $U_r\mathcal X_{r,\lambda}$ is
$$
     e_{r,\lambda}=h+t^2\left(\binom h2+c_\lambda-r\right).
$$
This follows from (2) at integers and then analyticity. For
a single lower addition of content $c$, the drop is
$1+t^2(h-c)$. At $0\le t\le 1/\sqrt{2k}$ this is at least
$1/2$. By the selection rule the same lower bound applies
to every contributing pair of different ranks, with the
larger eigenvalue always at smaller rank.

Now form $B=[D,H]$. The singularity of $D$ cancels **exactly**.
The only entries are legal additions with weight
$(1-(b-1)t^2)^{-1/2}$ and their negative transposes. In an
eigenbasis of $H$ define a linear filter by multiplying entry
$i,j$ by $1/|e_i-e_j|$ for gaps at least $1/2$, and zero
otherwise. Call the result $\mathcal F_H(B)$. Then
$$
          \boxed{\dot U=\mathcal F_H(B) U,\qquad U(0)=I.}       \tag{7}
$$
Indeed $B_{ij}=(e_j-e_i)D_{ij}$ there. The multiplier supplies
precisely the two signs of §4 and $B$ vanishes within each rank.
The formula extends to zero by continuity. There it is edge
addition minus deletion. For $k\le p<2k$ one can use the
smaller cutoff $1-(k-1)/p$ up to the desired endpoint, with a
corresponding cost penalty.

## 6. Gate cost and precision

Fix $p\ge2k$ and write $T_*=1/\sqrt p$. We explain why (7)
can be used without access to the eigenbasis.

**Primitive blocks.** An addition has at most $k^2$ forward
and $k$ reverse proposals. Prepare a uniform ordered source
and target on one side, and a uniform edge ordinal on the
other. Send rejected proposals to orthogonal flags and use a
controlled amplitude for the weight. The selected edge is
recoverable from the two matchings, so these preparations
give a block of the addition matrix at scale $O(k^{3/2})$.
Include its negative transpose to encode $B$ at the same order
of scale. The swap terms of $H$ use $O(k^2)$ ordered proposals
with invalid ones rejected. Each query costs $\widetilde O(k)$
by reversible scans and sorting. These constructions work on
coherent $t$ and use no indexed memory assumption.

**Filtering.** For $|x|\ge1/2$ use
$$
 \frac1{|x|}=\frac2{\sqrt\pi}\int_0^\infty e^{-v^2x^2}\,dv,\qquad
 e^{-v^2x^2}=\mathbb E_{z\sim N(0,1)} e^{i\sqrt2 vzx}.
$$
For inverse-polynomial local error $\delta$ in $\epsilon/(k+1)$,
truncate $v$ and $|z|$ at $O(\sqrt{\log(1/\delta)})$ with
sufficient constants. The Gaussian tails give uniform scalar
error $O(\delta)$ on the required gaps. A rectangular grid of
polynomial size in $k,1/\delta$ suffices by bounded derivatives
on $|x|=O(k)$. Uniform grid preparations and controlled amplitudes
for the density cost only logarithmic precision and give
polylogarithmic normalization. Replace the exponential by
$$
              e^{i\sqrt2 vz H} B e^{-i\sqrt2 vz H}.
$$
Scalar error carries over to operator norm at polynomial cost.
There are only $O((k+1)^3)$ distinct eigenvalues by the content
formula, and one can sum the norm errors over all pairs of
spectral projections. Nothing is required of the scalar filter
on the smaller gaps, since the exact $B$ is zero there.
Simulation errors of the conjugations are budgeted separately
by the triangle inequality for the linear combination.
Use matched forward and adjoint circuits for each grid point
and take the Hermitian part after multiplying by $i$. Arithmetic
also uses $O(\log(p+1))$ bits for the endpoint size.

**Two evolutions.** For a fixed $t$, simulate $H$ for time at
most logarithmic in the precision, in the interaction picture of
the diagonal $b-t^2b(b+1)/2$. This diagonal is a direct phase on
the number of holes. The remaining scale is
$O(tk^{3/2}+t^2 k^2)=O(T_* k^{3/2})$. Thus the cost per
filtered block is $\widetilde O(k(1+T_*k^{3/2}))$.
The outer evolution of $i\mathcal F_H(B)$ has scale
$\widetilde O(k^{3/2})$ for time $T_*$. The factor $i$ makes
the generator Hermitian in the Schrödinger convention. Its
simulation takes $\widetilde O(1+T_*k^{3/2})$ filtered blocks.

For both costs one can use the
[time-ordered series implementation](../marks/mark-continuation.md#4-an-ordinary-copy-frame-on-any-skew-diagram).
Break time into intervals of bounded integrated block scale, use
logarithmic truncation order, and sort coherent time samples.
For the inner evolution, the interaction-picture time derivative
is bounded by twice the diagonal norm times the remaining norm.
For the outer one, use the finite Gaussian approximation itself.
The $t$ derivatives of $H$ and $B$ have polynomial bounds directly
from their entries and row degrees since $1-(b-1)t^2\ge1/2$.
Duhamel bounds the derivative of each conjugation by these norms
and the logarithmic simulation time. Thus both discretizations
require only polynomially many grid points, paid logarithmically.
Choose uniform majorants for the trial amplitudes and times.
All implementation tolerances can be inverse polynomial in
$(k+1)/\epsilon$ with squared tolerances for clean isometry errors.
This proves (1).

On physical input the two parity changes and conversion to
orbit coordinates use reversible sorts and uniform completion of
the partial matching. In each orbit pair the unmatched sources
and targets with independently selected ordered ordinary slots and
choose a uniform bijection on the remaining ordinary slots.
Every completion occurs once. This encoder and its adjoint also
give the [range flag](merge-pulse-bound.md#4-from-promised-encoders-to-a-unitary-on-all-permutations)
for the sign sector after the twist. Hence the operation extends
by identity on its complement within the stated physical cost.

## 7. Checks and remaining cost

The [dense reference](../../../experiments/merge_flow.py) builds
(3) and (4) directly and computes (7) by eigendecomposition for
testing. The [checks](../../../tests/test_merge_flow.py) compare
the total Hamiltonian with literal permutation orbit counts,
(2) with all qualifying words through $p=k=4$, (6) with physical
Young matrix coefficients, the polar with the full raw lift and
(7) with finite differences, including at zero. The finite gate
synthesis and large-size precision bounds have no numerical
benchmark here.

For example at $p=k^2$ the unsigned first-degree normalization
scale $k^{3/2}/\sqrt p$ is already $\sqrt k$. Equation (7)
can tolerate it by paying that factor twice on the **short**
register. At $p=2k$ both factors are order $k$. Besides the
single-orbit result, the problem for comparable sides is to
avoid this product of simulation costs. General ordinary
representations also lack the scalar orbit model used in (3).
