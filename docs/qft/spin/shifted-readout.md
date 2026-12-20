# A polynomial-height carry using two alphabets and a spin

Let $p\le q$, $m=pq$ even, $R=(q^p)$ and
$\beta_i=p+q+1-2i$. The [highest-weight carry](higher-carry.md)
can be implemented with
$$
                  m\,\operatorname{poly}(p,\log((m+2)/\epsilon))
                                                               \tag{1}
$$
bounded-arity gates and clean operator error $\epsilon$. Use
the [joint row circuit](row-inverse.md) for the normalized raising
product and its inverse, either on explicit colors or directly
on compact registers as in §6. Only a constant number of such
calls occur. The product is needed at the endpoint.
The transition between successive letters uses a compact space of
two ordinary Gelfand–Tsetlin patterns and $p^2$ fermion bits.

The resulting converter has exactly the copy convention of the
[triangular frame](triangular-gauge.md), so for even $p$ the full
physical swap has the same bound. In particular polylogarithmic
heights give quasilinear cost. A square still has $p=\sqrt m$.
This argument does not give a quasilinear unrestricted QFT.
The [two mixed couplings](thin-coupling.md) also have polynomial
height cost. The [checkpoint lower bound](stream-bound.md)
quantifies the cost of exposing the occupations at intermediate
steps on balanced rectangles.

## 1. A leading coefficient with an inverse-polynomial bound

Use the $m$-axis spin $D$ throughout, including on shorter prefixes.
Use $T$ for a shifted path of size $k$ and strict shape $\sigma$,
and $V_T:D\to (\mathbb C^p)^{\otimes k}\otimes D$ for its
[highest frame](higher-carry.md#2-highest-frames-with-a-fixed-spin-gauge).
Write $d_i$ for the first label of row $i$, $C_i=\gamma_{d_i}$.
At $n=k+1$, append row $t$, put $x=\sigma_t$ and $\nu=\sigma+e_t$.
For a legal extension the leading color formula there is
$$
 (I\otimes\langle t|)V_{Tt}=c_t V_T R_{t,n},
 \quad
 c_t^2=\prod_{a<t}\frac{(\sigma_a-x-1)(\sigma_a+x)}
                          {(\sigma_a-x)(\sigma_a+x+1)}
       \ \ge\ \frac{2}{t(t+1)} .                             \tag{2}
$$
The spin is implicit in the color evaluation. $R_{t,n}$ is the
two-axis rotation of equation (5) there, identity at $x=0$.
For ordinary highest spaces, appending color $j$ and projecting
to highest of weight $\mu=\lambda+e_j$ gives $b_j U_j$ for a
positive scalar and the positive-leading ordinary append isometry.
Here
$$
 b_j^2=\prod_{a<j}\frac{\lambda_a-\lambda_j+j-a-1}
                            {\lambda_a-\lambda_j+j-a}
                  \ \ge\ 1/j.                               \tag{3}
$$

Here is a derivation. Every strict path in question can occur in
the colored tensor. Extend it to a larger shifted double staircase
on the same alphabet by increasing rows from the top down, taking
even width large enough. Every path to that staircase occurs by
[the rectangular dimension argument](higher-carry.md#4-carry-columns-and-the-terminal-unitary).
The first $k$ spin axes in the larger ambient spin have the same
spectra of JM squares as in the smaller one. Indeed with an
unused axis when $k$ is odd, the larger spin restricts to copies
of the smaller full Clifford representation.

The leading probability depends only on the row lengths through
the added row. In the projected append of color $t$ at the new
weight, the old component for last color $a$ has weight
$\sigma-e_a+e_t$, so $a\le t$ and every old lowering used has
indices between $a$ and $t$. The same holds when spanning the
images of new lowerings to project them away. Indeed a contribution
from an old last color $b$ has total lowering weight $e_b-e_t$,
including the final lowering. Its simple-root coefficients are
nonnegative. The [Gram calculation](higher-carry.md#computing-8-without-the-tensor)
therefore uses only these colors. Its scalar does not depend on
the locations of the selected Clifford axes or the ambient spin
dimension, since the selected axes represent their Clifford algebra
faithfully in a full even spin. This proof works for ordinary
branching with even generators only.

If $a<t$ is addable with old length $y=\sigma_a$, compare the
two legal orders $a,t$ and $t,a$. The leading-word proof of the
[adjacent signs](higher-carry.md#3-the-adjacent-signs-on-the-frames)
and independence of $c_a$ from row $t$ give
$$
 \frac{c_t(\sigma)^2}{c_t(\sigma+e_a)^2}
   =1-\frac{q_y+q_x}{(q_y-q_x)^2}
   =\left(1-\frac1{(y-x)^2}\right)
      \left(1-\frac1{(y+x+1)^2}\right),\quad
            q_x=x(x+1)/2 .
$$
For the ordinary ratio the single factor is
$1-(\lambda_a-\lambda_j+j-a)^{-2}$ by the Young rule.

To see the boundary value, send all earlier lengths to distinct
positive multiples of $s\to\infty$, in decreasing order, holding
row $t$ fixed. For each $a<t$ the old-component vector $w_a$ in a
unit extended highest vector tends to zero. Indeed span its space
by the sorted lowering words of weight difference $e_a-e_t$,
each letter divided by $\sqrt s$. Their Gram tends to a positive
diagonal matrix times identity by the
[scaled Gram argument](higher-carry.md#6-how-large-can-the-legal-carry-be).
Only the final scaled length tends to zero, so all distinct
differences and pairwise sums used in that proof stay positive
in the limit. The overlap with each rescaled word is
$O(s^{-1/2})$. Its first adjoint raising on $w_a$ is either
zero or a component $-w_b$ or $-\gamma_n w_b$ divided by
$\sqrt s$, by the highest equations. The remaining rescaled
lowering word has bounded norm by the same Gram limit. Hence
$c_t^2\to1$. The ordinary proof omits odd letters.
The ratios telescope to (2) and (3), increasing earlier lengths
from the top down. The lower bounds follow at minimal gaps
$\sigma_a-x\ge t-a+1$ and $\lambda_a-\lambda_j\ge1$.

## 2. The compact carry and its legal projector

For $k>0$ let $\mathcal F_k$ consist of **even** operators $X$
between two copies of the $k$-site tensor with its spin. Each
site has $p$ colors. Every spin coefficient of
$X$ belongs to the even Clifford algebra on the first $k$ axes.
Require $t_i X=X t_i$ for $i<k$, using the difference lifts on
both sides. Normalize the operator inner product by
$\langle X,Y\rangle=\operatorname{Tr}(X^\dagger Y)/\dim D$.
Also use the odd version, with odd coefficients and
$t_i X=-X t_i$, as a computational intermediate.

On a matrix unit word with an increasing Clifford blade, conjugation
by $t_i$ exchanges both colors at neighboring positions, sends
the two occupancy bits to their exchange, and multiplies by
$(-1)^{\text{blade degree}}$ times a minus sign just when both
bits were occupied. Thus both versions together are the symmetric
space of two-color letters with a fermionic sign for exchanging
two occupied sites. In occupation coordinates a pair of colors
has one bosonic count and one fermionic bit. Section 5 uses a
different basis for the bosonic counts.

Write $\Pi^q_\sigma$ for projection to the joint highest space
of weight $\sigma$, and $\Pi_\lambda$ for ordinary highest.
The first projector is even and uses only the old spin axes.
On the weight space it projects onto the kernel of the sum of
$A^\dagger A$ over all positive even and odd raises $A$.
Use the even space with $X=X\Pi^q_\sigma$, sometimes also requiring
$X=\Pi_\lambda X$. The first condition is always imposed on the
right. Set $l=\ell(\sigma)$, $d=2^{l-1}$, $g=g^\sigma$ the
shifted tableau count, and
$$
 \Gamma_i=Q_{ii}/\sqrt{\sigma_i}\quad(1\le i\le l),
 \qquad
 \mathcal E_T(X\otimes z)=\sqrt{g/d}\,X V_T z .
                                                               \tag{4}
$$
The $\Gamma_i$ on the right highest space act as $C_i$ in each
frame. For even subsets $I$ take both products in increasing
order. Then
$$
 P_\sigma=\mathcal E_T^\dagger\mathcal E_T
   =\frac1d\sum_{I\text{ even}}
               (X\mapsto X\Gamma_I)\otimes C_I^\dagger .       \tag{5}
$$
This is a projector independent of $T$ apart from the positions
of the external diagonal axes. The external spin $z$ is a separate
register. In particular the carry space includes its coherent
correlations with $X$.

Indeed $X^\dagger Y$ commutes with the generators and hence
the JM elements. On highest frames this forces path diagonality
and commutation with every nondiagonal axis. The matrix
$V_T^\dagger X^\dagger YV_T$ is even, commutes with all future
axes and therefore consists of even blades on the diagonal axes
alone. The coefficients are independent of the path by the
off-diagonal exchange rule, which transports even blades without
sign. Legal adjacent exchanges connect all paths to the same
shape, since they are the linear extensions of its box order.
Taking the normalized trace against $C_I$ on each path
now gives (5), since the $d$ even blades are orthonormal.
The summands form a representation of the even-subset group,
the opposite product orders cancelling the blade signs.
Hence their average projects. Moreover (4) is unchanged by
each summand.

The range of (4) is the whole physical space of path $T$, or
its ordinary highest part when the left restriction is imposed.
For example all lowering words on the highest frame are obtained
from operators
$M\Pi^q_\sigma \Gamma_1^{\operatorname{parity}(M)}$
by compensating on the external spin. These are even intertwiners.
Use $\Pi_\lambda$ on the left for the restricted version.
Completeness follows from the [lowering span](higher-carry.md#2-highest-frames-with-a-fixed-spin-gauge).
Thus (4) is an exact unitary on the legal projector. It is
a coordinate identification used in the proof.

## 3. One loose site

At step $n=k+1$ use a common space with the old right condition
$X=X\Pi^q_\sigma$, the old projector (5), one extra **left**
color, and left ordinary highest condition at $\mu$. Interpret
it by (4) with the extra color passed through. We give two
unitary parametrizations of this space. Their composition
replaces the dense local matrix in the carry construction.
The first site is initialized directly with both colors one,
empty blade and unchanged external spin.

### Ordinary side

For input row $j$, $\lambda=\mu-e_j$, append left color $j$
and project the left ordinary JM element
$J_n=\sum_{i<n}S_{in}$ to content $\mu_j-j$.
This is $b_j U_j$ on the input by (3). Indeed that content
uniquely selects the ordinary extension $\mu$, where the weight
is already highest. Conversely on any vector in the loose space
the same test selects the old shape $\lambda$, and evaluation on
last color $j$ has old weight $\lambda$, necessarily highest.
These observations control the adjoint as well as the forward
block. The scalar $b_j$ can be amplified to one. The content
reads or erases $j$ on the image. Ordinary branching makes
the direct sum over $j$ onto.

### Shifted side

Start from the new compact frame $Y\in\mathcal F_n$ with left
and right conditions $\mu,\nu$ and new legal projector (5).
The label $t$ is supplied, $\nu=\sigma+e_t$. Apply $R_{t,n}$
from (2) to the external spin. Split off the last site of $Y$.
Apply the right shifted JM-square projector for $q_x$, then
evaluate on last right color $t$. These two operations remove
the right site, keeping its spin involvement. In symbols, before
evenizing the old spin coefficient, the matrix is
$$
          Z=Y\,1_{q_x}(L_n^2)(I\otimes|t\rangle).
$$
On the right, the selected predecessor has shape $\sigma$
and after evaluating the last color its weight is $\sigma$.
Consequently $Z=Z\Pi^q_\sigma$. By (2),
$$
                         Z V_T R_{t,n}=c_t Y V_{Tt}.            \tag{6}
$$

For clarity, the actual split produces $Z=Z_0+Z_1\gamma_n$,
where the old coefficient $Z_e$ has parity $e$. Each $Z_e$
separately has right support $\Pi^q_\sigma$ because this
projector is even and independent of the last axis. Convert the
odd branch to $Z_1\Gamma_1$ and apply $C_1\gamma_n$ to the
rotated external spin on that branch. This implements precisely
the second term under evaluation, since $\gamma_n$ commutes
with $V_T$ and $\Gamma_1 V_T=V_T C_1$. Combine both flags by
a Hadamard with clean output zero. Project onto (5) at the old
shape. This does not change the evaluation. The resulting
clean block on legal vectors equals the desired change to loose
coordinates times
$$
          a_t=\frac{c_t}{\sqrt2}\sqrt{\frac{g^\sigma d_\nu}
                                             {g^\nu d_\sigma}} .
                                                               \tag{7}
$$
Here $d_\theta=2^{\ell(\theta)-1}$. The desired change is the
unitary identifying the physical states in (6).

The image is the sector with **left** shifted JM square $q_x$.
Indeed $Y$ intertwines all $t_i$, hence both actions of $L_n^2$
on $Y$ agree. Conversely an ordinary highest vector on an old
path ending in $\sigma$ with this JM square is on the extended
path $Tt$. The range statement of §2 applies at that path.
This reads or erases $t$ and proves completeness of the shifted
parametrization. In the adjoint of the split, inserting last
right color $t$ on the old highest and projecting by the right
JM square forces the new path shape $\nu$ and weight $\nu$,
hence right highest. Symmetrizing the loose pair of sites by
the group average preserves both highest conditions since these
commute with $t_i$. In both directions the legal projector (5)
is included at the receiving end.

### Removing the apparently small amplitude

By the shifted tableau count formula,
$$
 \frac{g^\sigma}{g^\nu}
 =\frac{x+1}{n}\prod_{a\ne t,\ \nu_a>0}
 \frac{|x-\nu_a|(x+1+\nu_a)}{|x+1-\nu_a|(x+\nu_a)}.
                                                               \tag{8}
$$
For $x=0$ interpret the factors literally. Distinct positive
parts and legality give a lower bound $1/(p+1)$ for the product.
The factors with $\nu_a>x+1$ exceed one, and the remaining
factors are bounded below by the telescoping product of
$d/(d+1)$ on distinct positive differences $d=x-\nu_a$.

Move the right JM-square projector **through $Y$** to the left.
This holds for every even intertwiner, because $L_n$ is in the
generator algebra. Equivalently, in the adjoint the group average
of $L_n^2 Z'$ equals the group average of $Z' L_n^2$ for every
even loose map $Z'$ by orthogonality against the invariant space,
and likewise for spectral projections. The left projector now
commutes with evaluating the last right color. Thus the site
split can be implemented directly with last right color fixed to
$t$, multiplied by $\sqrt{n/(x+1)}$ before the remaining operations.
This is the **normalized annihilation** of §5. Its output
normalization cancels the first factor of (8) in (7).
After polynomial-in-$p$ block normalization the resulting
amplitude is at least $1/\operatorname{poly}(p)$.

Apply the left square test **before** the parity correction,
on the two old coefficients with the last spin occupancy bit.
Only after that test is the right highest condition at $\sigma$
guaranteed. The test uses the first convention of §4.

### Coherent use of the blocks

For each branch label the forward block and its adjoint take
the legal spaces to one another with the same positive scalar.
Therefore two reflections about clean ancillas give ordinary
two-dimensional amplitude amplification on each singular pair.
A common public number $r=\operatorname{poly}(p)$ of iterations
suffices. Thin each amplitude to $\sin(\pi/(4r+2))$ first,
using the known scalar and a flag. This works in superposition
without testing whether an unknown state is legal. Equations
(2), (3), (7) and (8) use products of polynomially many small
rationals. Their controls and the shapes $\mu,\sigma$ are
computed from the respective input and output counts, so no
copy of the consumed row has to be retained.

## 4. Compact spectral tests

A local price in what follows means
$\operatorname{poly}(p,\log((m+2)/\epsilon))$ gates and qubits.
A cheap block gives the desired operator divided by a known
normalization in $[1,\operatorname{poly}(p)]$ as the clean matrix
corner of a unitary available at local price.
Sums of polynomially many such terms with polynomially bounded
coefficients, and products of constantly many, again have cheap
blocks by preparing selection labels, selecting, and reversing
preparation. Large factors below are combined **before** forming
a block. We never pay for a sequence of polynomially many
multiplicative normalizations.

There are two left-action conventions.

* After the site split on $Z_0+Z_1\gamma_n$, $\gamma_n$ on the
  left flips the last bit with sign $(-1)^{\text{old degree}}$.
  Old $Q_{ab}$ acts on the old coefficient from the left,
  changing its parity. Keep both parities, imposing signed
  intertwining with the old generators for odd coefficients.
* With the legal external spin as in (4), old $Q_{ab}$ acts
  by $X\mapsto Q_{ab}X\Gamma_1$ with $C_1$ on the external
  spin. The last axis acts on that external spin directly.
  These formulas follow by evaluation and its adjoint. More
  explicitly the displayed old operation commutes with (5)
  because moving $\Gamma_1$ past a right blade has the same sign as
  moving $C_1$ past the corresponding external blade.

In both conventions $E_{ab}$ acts from the left on old coefficients.
Write $Z$ in this section for the last spin axis. Then
$$
 J=\sum_{a,b}E_{ab}\otimes e_{ba},\quad
 Q=\sum_{a,b}Q_{ab}\otimes e_{ba},\qquad
 L=(ZJ-Q)/\sqrt2,                                           \tag{9}
$$
where the matrix unit acts on the loose left color. These are the
ordinary JM, the odd swap sum and the shifted JM. $Q$ is Hermitian
and anticommutes with $Z$. All three operators preserve the
total left weight $\mu$ and the old left shifted path projectors
in the physical realization. Individual old $Q_{ab}$ anticommute
with each old generator, which suffices for its squares. Equivalently,
on invariant coefficients one may impose the old shifted
**shape** using the sum of its JM path projectors. There is no
measurement of the unknown path.

### Which weights occur

The following uniform bounds apply at every invocation of a
spectral test. In the loose space the old shifted shape is
$\sigma$ by the right condition. For the raw split of $Y$ it
is some $\nu-e_r$, even before the right-site color is evaluated,
by the intertwining relation and shifted branching. The extra
right evaluation acts only on the last right color and commutes
with the old shifted shape tests. These statements hold on the
corresponding adjoint inputs after undoing the parity correction,
as the old left shape there is $\sigma$.

In particular the raw right weight $\nu-e_t$ by itself would
give insufficient information. The actual right predecessors
before projection have shapes $\nu-e_r$ even when $r\ne t$.
The old JM squares commute with right evaluation at the loose
site and with toggling its occupancy, so the parity-resolved
coefficients have the same support bound. In the adjoint the
old right shape initially equals $\sigma$. Undoing evenization
uses only right $\Gamma_1$ and the last axis, both preserving
that shape. The left test preserves the old right condition.
When the loose pair is symmetrized the right projection
identity in §3 puts its image in the new highest sector. Thus
the possibly deficient old weight is never used as a certificate
of old highest status.

The total left weight $\mu$ differs coordinatewise from the
old left shifted shape by $O(p+1)$. This follows from the
[odd-subset bound](higher-carry.md#4-carry-columns-and-the-terminal-unitary)
for the ordinary highest part inside the pertinent shifted shape,
before the left test starts. On the append side use the old
ordinary highest and one extra color. On the split side use
the new ordinary highest. Illegal labels that violate this public
bound can be bypassed before doing any work. Further, **every**
old ordinary type $\lambda'$ in a fixed old shifted shape differs
from that shape by at most $p$ per part, again by the odd-subset
bound. Thus the entire reducing subspace for (9), at those old
shapes and total left weight, has old ordinary highest types
within $O(p)$ per part of $\mu$, even for states no longer
ordinary highest.

Among the old site pairs at most $p^2$ are fermionic. The remaining
bosonic tensor has an ordinary left highest type $\tau$ which
becomes $\lambda'$ by adding that many boxes. Thus $\tau$
and its weight lie within $O((p+1)^2)$ per part of $\mu$.
The right bosonic side satisfies the analogous bound from its
old shifted shape and its old weight. On the raw split one may
use any predecessor of $\nu$ with right weight $\nu-e_t$.
These bounds also hold for the unsplit legal endpoints. Only
this near-top region is needed for the oscillator operations of §5.

### Access to the ordinary contents

On the bosons alone let $J_b$ denote the ordinary JM of the loose
left site against those sites. It is diagonalized by coupling one
fundamental letter to the left bosonic pattern, giving content
$\tau_i-i+1$ for addition to row $i$. For $J$ first expand the
at most $p^2$ fermionic pairs as an antisymmetrized list, with
the usual permutation signs. This takes local price by preparing
a uniform permutation and sorting, since each occupied **pair**
is distinct. Couple their left letters, in order, to the bosonic
pattern by ordinary fundamental Clebsch–Gordan (CG) steps, keeping
the addition path. Couple the loose site last, obtaining content
$\lambda'_i-i+1$. This is the ordinary JM rule restricted to the
boson carrier with its Specht index idle. After a content test
or phase reverse the couplings and list expansion. Functions
of $J$ preserve the antisymmetry by invariance under reordering
the paired fermions. The [ordinary Schur and CG costs](../marks/box-decoder.md#5-gate-accounting-for-the-embeddings)
fit the local price here. Thus spectral tests and phases of $J$
or $J_b$ are cheap, even though the norms may grow with $m$.

### Preconditioning the shifted JM test

For clarity define
$$
 S=\sqrt{J+pI},\quad S_b=\sqrt{J_b+pI},\qquad
 W=\sum_a\sqrt{\mu_a+1}\,|a\rangle\langle a|.
$$
All arguments of the two operator square roots have eigenvalues
at least one. Section 5 proves that $W-S_b$ has a cheap block,
and that $Q$ has a decomposition
$$
                        Q=W B+B^\dagger W                     \tag{10}
$$
with $B$ cheap and anticommuting with $Z$. The same cheap
difference holds for $W-S$. Indeed $S-S_b$ solves
$S(S-S_b)+(S-S_b)S_b=J-J_b$, whose right side is the JM sum
over at most $p^2$ sites. Expand this equation between the
spectral projectors of $S$ and $S_b$, dividing the corresponding
blocks of $J-J_b$ by the sum of the two spectral values, at least
two. Only polynomially many integer contents for each operator
are needed, in the known intervals of radius $O((p+1)^2)$ about
the parts of $\mu$. The expansion can be sandwiched by the
known bosonic near-top shape and weight windows. On the promised
states the windows are identities. $J,J_b$ both preserve the
bosonic shape, fermion number and total weight. Consequently
the same intervals, enlarged by $O(p^2)$, suffice on these
windows by ordinary branching. This argument avoids taking a
small difference of large blocks numerically.

Let $D_0=ZJ/\sqrt2$, $V=-Q/\sqrt2$ so $L=D_0+V$. On the
promised reducing subspace use the joint sign and content blocks
of $Z,J$, and write $D_i$ for their signed values. There are
only polynomially many different blocks. They reduce the old
shifted shape conditions. Equations (9)–(10) give
$$
 \|V_{ij}\|\le C\sqrt{1+|D_i-D_j|},\qquad
                        C=\operatorname{poly}(p).
                                                               \tag{11}
$$
In fact replace $W$ in (10) by $S+(W-S)$. The difference terms
are cheap. For the others use the left or right spectral value
of $S$. Only opposite signs of $Z$ occur, and ordinary contents
are bounded below by $1-p$. Thus each needed value is at most
$O(\sqrt{p+|D_i-D_j|})$. This also gives actual cheap blocks for
the scaled entries. Individual terms in (10) need not preserve
the old shape conditions. Use windows broad enough for the
intermediate states after one boson or fermion creation or removal,
which changes the shape and weight estimates by at most a constant.
Only the combined block and its adjoint are used on the reducing
subspace.

To test eigenvalue $\zeta=\pm\sqrt{q_x}$ define
$$
 F=(I+|D_0-\zeta|)^{-1/2},\qquad
 H=L-\zeta I,\qquad A=F H F .
$$
$F$ has a unit-normalized block by content arithmetic. The diagonal
term $F^2(D_0-\zeta)$ is bounded by one. For each term in the
expansion of $F V F$ using (11), combine both scalar factors of
$F$ with the spectral value of $S$ before performing the selection.
Since $1+|D_i-D_j|\le(1+|D_i-\zeta|)(1+|D_j-\zeta|)$ this gives
a cheap block of $A$. One may explicitly symmetrize the block
with its adjoint. To avoid any issue with window truncations,
use the same Hermitian expression for the two terms of (10)
and project on both sides to the specified windows, which contain
the entire promised subspace. On that subspace the sum is exact
and Hermitian and leaves it invariant.

The key gap estimate costs no power of $m$. Let $G=F^{-1}$
for analysis only, $P$ project onto $\ker H$, and $R=H^+$.
By the shifted content rule the nonzero spectrum of $H$ has
absolute value at least $1/\sqrt2$ since successive
$\sqrt{q_x}$ are separated by at least that amount. For any
vector $v$ in the reducing subspace, put $U=\operatorname{sgn}(D_0-\zeta)$.
Using (11) with the polynomial number of blocks gives
$$
 \|Gv\|^2\le\|v\|^2+|\langle Uv,Hv\rangle|
                  +\operatorname{poly}(p)\|Gv\|\|v\|.
$$
Indeed $\sqrt{1+|D_i-D_j|}\le G_i+G_j$.
First take $v$ in the kernel, then $v=Ru$ on unit $u$, to get
$\|GP\|,\|GR\|\le\operatorname{poly}(p)$. By adjointness the
same holds with $G$ on the right. Finally take $v=RGu$. Now
$\|v\|\le\operatorname{poly}(p)$ and
$|\langle Uv,(I-P)Gu\rangle|\le\|Gv\|+\|v\|\|PG\|$.
Hence $\|GRG\|\le\operatorname{poly}(p)$.
Since $A(GRG)A=A$, compression of $GRG$ to the support of $A$
is $A^+$. This proves an inverse-polynomial nonzero singular gap.

For a cheap block with such a gap one can flag the zero singular
subspace at local price. Reflect about the input and pulled-back
output clean subspaces. The two reflections give rotation angles
twice the arcsine of the scaled singular value, using a minus sign
on their product to center the zero at phase zero. Attenuate by
an extra factor of two to avoid the other endpoint. Phase estimation
to inverse-polynomial precision, coherent majority to exponentially
small failure and reversal after copying the flag give the desired
clean test. The signal subspaces for different singular pairs are
orthogonal. This works on a reducing subspace even if the extension
outside it has no gap.

This first test gives $P'$ onto $\ker A=G\ker H$. Use it to form
a block of $F P'$. Its range is $\ker H$ and its nonzero singular
values are at least $1/\|GP\|$ since $G$ on this range is a
right inverse. A second zero test, on the left singular space,
therefore gives $P$ itself. Combining both signs without
distinguishing them on output tests $L^2=q_x$. Test zero only
once. Reading all possible last rows or projecting to one
specified row costs local price. No individual old shifted
projector has been assumed available.

## 5. Weighted operations on the compact registers

Write $b_{uv}$ for annihilation of a bosonic pair and $f_{uv}$
for fermionic annihilation in a fixed order. On $M$ bosonic sites
store the common ordinary partition $\tau$ and its two $U(p)$
Gelfand–Tsetlin (GT) patterns. Indeed ordinary Schur transforms
on the two alphabets identify their simultaneous-permutation
invariants with the direct sum of the two GT spaces at common
shape, times the normalized Bell pair of the two equal Specht
indices. This is the symmetric space on $p^2$ boson modes.
Fermions use their $p^2$ occupation bits directly.

### Telescoping the square-root weights

We give details because direct implementation of a creation
operator with normalization $\sqrt M$ would lose the local
price. Use the [ordinary fundamental CG recursion of Bacon,
Chuang and Harrow, §V](https://arxiv.org/pdf/quant-ph/0601001#page=20)
on one bosonic GT pattern and a loose color. At level $d\le p$
it converts a lower addition branch or a letter $d$ into the
new addition branch by a unitary of size at most $d$ on a
fixed block. The block is specified by the old $d$-row shape
$\alpha$ and the new $(d-1)$-row shape $\eta$. The construction
uses consistent real Schur conventions on the two alphabets,
so a choice of phase for an ordinary edge cancels in pair
annihilation. Use the positive-leading convention in (3) when
exposing ordinary Young coordinates.

The outgoing contents are $b_i=\alpha_i-i+1$. The incoming ones
from the lower recursion are $a_j=\eta_j-j$ for $j<d$, since
that old subshape is $\eta-e_j$. For the channel of color $d$
use $a_d=|\alpha|-|\eta|$. Omit absent channels.
Let $U$ be this reduced unitary. Then
$$
 U^\dagger\operatorname{diag}(b_i)U
    =\operatorname{diag}(a_j)+
          \sum_{j<d} (c_j|j\rangle\langle d|
                       +\bar c_j|d\rangle\langle j|).
$$
This follows by compressing the ordinary JM sum of matrix units
to loose colors $<d$, where it is the lower-rank JM sum, and
to color $d$, where it is the old count of that color. Without
the last channel the reduced operation just intertwines the two
diagonals.

On the near-top windows of §4 we have
$0\le a_d-\alpha_d\le K=\operatorname{poly}(p)$ whenever
color $d$ is present. In fact every old subshape is
coordinatewise bounded by the top shape, and at rank $d-1$
its size equals the total old weight through that color.
The difference from the sum of the first $d-1$ top parts is
at most $O((p+1)^3)$ by the weight bounds. This also bounds
$\sum_{i<d}(\alpha_i-\eta_i)$ for the color-$d$ channel.
Equivalently, even when following other channels, the intermediate
old subshape differs from $\eta$ by at most one box, so this
bound with one extra unit holds on the entire block.

Shift the arrowhead by $(p-\alpha_d)I$. The result is positive
definite by its eigenvalues. Its Schur complement gives
$$
   \sum_{j<d}\frac{|c_j|^2}{a_j+p}
    \le\sum_{j<d}\frac{|c_j|^2}{a_j+p-\alpha_d}
    \le a_d+p-\alpha_d\le K+p.
$$
Put $\Delta=\operatorname{diag}(\sqrt{b_i+p})U-
U\operatorname{diag}(\sqrt{a_j+p})$.
For $j<d$, the numerator of $\Delta_{ij}$ after rationalizing
is $c_j U_{id}$. These columns therefore contribute at most
$K+p$ to its squared Frobenius norm. For the last column use
$|\sqrt{b_i+p}-\sqrt{a_d+p}|^2\le |b_i-a_d|$.
Both $b_i+p-\alpha_d$ and $a_d+p-\alpha_d$ are positive
and $\sum_i b_i|U_{id}|^2=a_d$, so this column contributes at
most $2(K+p)$. Thus each $\Delta$ has a cheap block by computing
its polynomial-size entries, dividing by a safe polynomial bound
and using a uniform row and column selection. Inactive branches
and blocks outside the windows may be set to zero.

The lower-channel incoming weight is exactly the preceding
outgoing square-root weight. On a letter that is still waiting
to enter the recursion take the weight $\sqrt{a_d+p}$ of its
actual old boson count $a_d$ at that color. Thus summing the
$\Delta$ blocks with the ordinary CG prefix and suffix around
each gives the difference of the two endpoint weighted transforms
by telescoping. Undoing the complete CG gives a cheap block of
$S_b-W$ after the input correction
$\sqrt{a_d+p}-\sqrt{\mu_d+1}$, bounded by
$O(p+1)$ because at most $p^2$ old letters are fermions.
The intermediate CG controls depend on the partially updated
patterns. Their ordinary recursion is a reversible circuit, so
the unchanged parameters of each reduced block are available at
the point of replacement. This proof uses no transform of large
spin with polylogarithmic cost as an extra assumption.

### Normalized annihilation

For boson removal let $\kappa=\tau-e_r$. In the GT basis
$b_{uv}$ is the sum over legal $r$ of two inverse fundamental
CG steps with loose outputs $u,v$, and scalar
$$
 s_r=\sqrt{M f^\kappa/f^\tau}
     =\sqrt{\tau_r+p-r}
          \left(\prod_{i\ne r}
             \left(1-\frac1{\tau_r-\tau_i+i-r}\right)
          \right)^{1/2}.
                                                               \tag{12}
$$
Here $f$ counts ordinary tableaux. Splitting the last paired
site in the Specht Bell pair gives $\sqrt{f^\kappa/f^\tau}$
and annihilation is $\sqrt M$ times that split. The second
identity is the ordinary hook ratio. The product is at most
$p$ since only earlier rows can increase it and their factors
are bounded by $1+1/(r-i)$. The first factor is precisely the
outgoing CG weight $\sqrt{\kappa_r-r+1+p}$ in the forward
direction.

On either alphabet one can thus divide the annihilation by the
square root of the **total count of its removed color**, or by
the square root of that count plus one, at local price. For the
chosen inverse CG move its outgoing-content weight through to
the loose color by the preceding telescope, now taken in reverse.
There it is $\sqrt{a_d+p}$ plus the bounded difference, and
$a_d$ is the surviving bosonic count of the removed color $d$.
The requested divisor is at least $\sqrt{a_d+1}$ on nonzero
terms. Both the ratio of the main term and the divided error
are polynomially bounded. Use zero on a vanishing count.
The other inverse CG is unweighted, and the bounded second factor
of (12) can be inserted on the branch register. Sum over $r$
with public polynomial normalization. All old and new counts
can be computed by GT weight differences and fermion occupations.
A common shape is recovered from $\kappa,r$ when needed, and
branch erasure in a sum is part of its block encoding.

For the split of §3, last right color $t$ has count $x+1$.
The scaled split is $b_{ut}/\sqrt{x+1}$ for the unoccupied
last spin bit and $f_{ut}/\sqrt{x+1}$ for the occupied bit,
summed into loose left colors $u$. In the fermionic case take
the sign for moving the removed factor to the **end** of the
wedge, preserving the increasing-site blade order. This follows
by splitting a uniformly symmetrized word at its last site.
It gives exactly the promised $\sqrt{n/(x+1)}$ enhancement.
The projectors and odd correction remain as in §3.

Finally old left multiplication is
$$
 Q_{ab}=\sum_c (f_{ac}^\dagger b_{bc}
                        +b_{ac}^\dagger f_{bc}).
$$
This follows by toggling the site in the blade, with the sign of
the number of earlier occupied positions, and using normalized
occupation states. Right multiplication has the analogous color
transpose and the sign of the number of **later** occupied
positions. For instance right $Q_{ii}$ uses
$\sum_c (f_{ci}^\dagger b_{ci}-b_{ci}^\dagger f_{ci})
(-1)^{\hat f}$ with $\hat f$ the old fermion number.
These identities can also be checked by summing over all positions
of one fixed new site configuration. The bosonic multiplicity
and normalization give precisely the ladder square roots.

Divide the first term of the left formula times $e_{ba}$ by
$\sqrt{\mu_b+1}$. The old count of $b$ is $\mu_b-\mathbf1_{a=b}$.
Normalized annihilation thus makes this a cheap block. Sum over
all colors and include the right and external correction from
§4 where required. This is $B$ in (10), since the **outgoing**
loose color is $b$. The other term is its weighted adjoint.
$B$ flips the sign of the last spin axis by oddness in the raw
split convention, or by its external $C_1$ factor in the legal
convention. The same normalized annihilation and its adjoint
give right $\Gamma_i$. On its specified weight right $\Gamma_i$
is unitary, including outside highest vectors, since $Q_{ii}^2=E_{ii}$.
It preserves the right highest condition when present. Therefore
turn each such cheap block into a clean operation by the
constant-amplitude adjustment of §3. For this last amplification
the operation and adjoint on highest inputs stay in the near-top
windows. The collapsed adjoint block is exact there, so no
test of these highest inputs is used.

Use controlled right $\Gamma_i$ and external $C_i$ to implement
(5) by a uniform average of the even subsets. The subset signs
are fixed by the displayed orders. The projector can equivalently
be tested by commuting involutions for the pairs $\{1,i\}$.
These tests commute with the left action represented as in §4.
They require polynomially many gates in the local parameters.
A diagonal count register supplies $\sigma_i$, and the external
spin axes at diagonal births can be parked and restored by the
[carry wiring](higher-carry.md#precision-and-circuit-implementation).

## 6. Terminal conversion and cleanup

At the rectangular endpoint let $U$ be the normalized
[raising product](row-inverse.md) from the ordinary determinant
to the shifted highest space, extended by zero. Its adjoint
is $U^\dagger$ with the same partial-isometry convention.
Write $r=\binom p2$, $g=g^\beta=f^R$.
The following operators are normalized vectors of the compact
space for even subsets $I$.
$$
         X_I=g^{-1/2} U^\dagger\Gamma_1^r\Gamma_I.
$$
They are orthonormal by Clifford traces. They are even
intertwiners since $U$ has parity $r$ and intertwining sign
$(-1)^r$. Under (4) the desired legal encoding of a spin $z$
on path $T$ is
$$
               \frac1{\sqrt{d_\beta}}
               \sum_{I\text{ even}} X_I\otimes C_I^\dagger z .
                                                               \tag{13}
$$
Indeed every term evaluates to the same vector up to normalization,
and together they give $U^\dagger V_T C_1^r z$, precisely
the [full carry column](triangular-gauge.md#1-an-unnormalized-change-of-basis).
Their superposition is invariant under (5), and the rectangular
dimension argument makes (13) onto the whole legal endpoint.
This is where the absolute copy gauge is fixed.

Here is a clean implementation of (13). Temporarily expand to
two explicit color words and two spins, vectorizing operators by
$X\mapsto\operatorname{vec}(X)/\sqrt{\dim D}$.

1. Prepare the normalized vector of $\Pi_R/\sqrt g$ by a
   [uniform pair of ordinary tableaux](../marks/box-decoder.md#5-gate-accounting-for-the-embeddings),
   the known determinant GT patterns, two inverse ordinary Schur
   transforms, and a spin Bell pair. A uniform superposition of
   even labels $I$ also controls $C_I^\dagger$ on the external spin.
2. Right multiplication by $U^\dagger$ is the conjugate raising
   circuit on the second half. Then right multiply by
   $\Gamma_1^r\Gamma_I$. On explicit colors each axis is the
   normalized sum on sites of its color, implementable by sorting
   the sites and their spin axes, applying a uniform axis and
   undoing the sort. Use transposes on the second half for right
   products. This prepares $X_I$ with label $I$ still present.
3. To erase that label, temporarily apply $U$ on the first half.
   The vectors now represent
   $\Pi^q_\beta\Gamma_1^r\Gamma_I/\sqrt g$.
   Conjugation by $\Gamma_a$ has eigenvalue
   $(-1)^{r(1-\mathbf1_{a=1})+\mathbf1_{a\in I}}$
   on this vector by the Clifford relations. The signs read all
   bits of $I$ with their known offsets and do not distinguish
   any external spin amplitudes. XOR these signs into the label
   and undo the temporary application of $U$.
4. Convert the two explicit spins to the increasing Clifford-blade
   basis by the inverse [Bell encoding](mixed-spin.md#3-a-hook-coupling-without-a-separate-terminal-exchange).
   Compress the signed symmetric word to fermion bits and the
   bosonic GT patterns. Specifically, stably split off the occupied
   positions and their subset. The subset is uniform at each
   fermion number, because crossing an unoccupied site has no sign.
   Remove it by inverse uniform subset preparation. The occupied
   pairs form an alternating word on distinct pairs and reduce
   by sorting, compensating the sign, and reversing the uniform
   permutation. Apply both ordinary Schur transforms on the
   unoccupied pairs. Remove the normalized equal Specht pair
   and the duplicate endpoint. The operation is reversible on
   the entire invariant space.

All variable lengths here fit public size $m$ and use reversible
scans and sorting. [Uniform permutations](hook-batch.md#3-coherent-uniform-permutations-give-worst-case-permutations)
or subsets can be prepared by sequential uniform choices and reversible ranking
or routing, within $\widetilde O(m)$ gates. The ordinary Schur
and tableau routines cost $m$ times a polynomial in $p$ and
the logarithms. Thus the terminal map has the claimed cost,
including all reversals. It is applied backwards to clear the
carry after the forward stream.

### An endpoint using only compact registers

In fact (13) needs only local price, apart from locating the
external diagonal axes. The normalized determinant projector
$\Pi_R/\sqrt g$ is a **single basis state** in the compact
coordinates. Both GT patterns are the unique determinant ones
and all fermion bits vanish. This follows from the normalized
Specht pair convention and the identity spin blade. We implement
steps 2 and 3 entirely in these coordinates, omitting step 4.

During each raising circuit the idle alphabet stays ordinary
highest at $R$ or $\beta$. For right multiplication creating
$U^\dagger$ the idle left side is at $R$. For left multiplication
to read the monomial signs and its reversal the idle right side
is at $\beta$. The diagonal axes preserve their highest spaces.
Thus throughout each of these promised computations the bosonic
type $\tau$ on either alphabet is a subdiagram of the idle
type with at most $p^2$ sites deleted. This bound holds on the
entire space with the stated idle condition since coupled
fermions add at most $p^2$ boxes. In particular
$$
 d_0=\max(0,q-p-p^2)\le\tau_i\le q+p,\qquad
 |\tau|-p d_0\le p(p+p^2).
$$

The [row graph reflection](row-inverse.md#4-average-the-output-address-and-reflect-about-a-graph)
uses only active color counts, permutations, ordinary and odd
collective matrix units, and work controls. Each of these carrier
operations has a compact implementation.

* For the ordinary operations on the bosons, subtract $d_0$
  from **every GT entry**. This tensors out a determinant power
  and leaves a pattern of size at most $p(p+p^2)$. Use the
  standard GT phases with positive simple-root raising
  coefficients. They are preserved by the determinant twist,
  since restricting that twist down the GT chain shifts every
  row by the same amount and the simple-root action is unchanged.
  Expand that pattern by the inverse ordinary Schur transform with any fixed
  legal tableau of its shape, and expand the fermionic pairs
  into their signed list. Apply the ordinary color action to
  the resulting short words and undo the expansions. For a
  permutation of colors include $\det(g)^{d_0}$. For a diagonal
  generator add $d_0$, while off-diagonal generators have no
  determinant correction. The action preserves the boson Specht
  label and the antisymmetry of the fermion list, so reversal
  restores all work on the clean block. In particular a sum of
  at most $O((p+1)^3)$ single-site matrix units implements each
  ordinary off-diagonal generator with polynomial normalization.
  Compute the actual counts, including the offset, for the
  source and target projections of the row graph.
* For odd operations use the unshifted GT patterns and (12).
  The coefficient bound is $\sqrt{p(q+2p)}$ on this window.
  In row $a$ a step with $h$ active source colors divides its
  odd part by $\sqrt{w+h-1}$ with $w=q-a+1\ge1$.
  Since $q\le w+p-1$, the divided coefficients have polynomial
  size in $p$. Both orders of the boson and fermion ladder
  operators can be used, allowing one extra box in the window.
  The same estimate holds for $\Gamma_i$ at $\beta$ since
  $\beta_i\ge q-p+1$. Thus these blocks cost local price.

All bounds can be enforced by bosonic windows at the exterior
of the blocks. The ideal row operators and their adjoints keep
the idle condition and commute or anticommute with the simultaneous
generator action in the required parity. Thus their **combined**
blocks preserve the claimed windows on the promise even when
individual terms leave the idle highest space. The row graph
gap is inverse polynomial in $h$ before block normalization.
Replacing the explicit tensor implementations by these blocks
with a larger polynomial normalization still gives a kernel
test at local price.

In particular, for the right side apply the conjugate circuit.
The replacement for a carrier operator $A$ is
$X\mapsto XA^\dagger$. This assignment preserves product order
and adjoints, and conjugates scalar coefficients. A right odd
axis uses the **later-position** sign of §5, a left one the
earlier-position sign. Intermediate vectors can use either
parity. For example, right multiplication by
$\Gamma_1^r\Gamma_I$ applies the $r$ copies first and the
indices of $I$ in ascending order, with the total degree sign
evaluated anew at each step. These are literal actions on the
vectorized operator. The external spin does not participate in
them. Its only controlled product in (13) is $C_I^\dagger$.
The conjugation tests in step 3 use both sides of the operator,
including both signs. Their implementation has no dependence
on the external spin state.

Uniform subsets, controlled monomials, and the $O(p^2)$ row
steps together take local price. This alternative needs only
$\operatorname{poly}(p,\log((m+2)/\epsilon))$ extra workspace
beyond the paths and spin, using the same parking convention
for the diagonal axes as in the stream.

### Error and scope

The aggregate local prices above use a fixed number of nested
levels of block sums, singular-subspace tests, and amplitude
amplifications. The number of terms and the inverse gaps at
each level are bounded by fixed polynomials in $p$. For
example all window widths can start at $100(p+1)^3$ and
increase by a factor of ten at each nested use, with ample
room for the displayed one-site changes. Scalar amplitude
products use polynomial-bit rational arithmetic and square
roots, computed to a polynomial number of bits in $p$ and
$\log((m+2)/\epsilon)$. Ordinary reduced CG entries have the
[standard efficient construction](../marks/box-decoder.md#5-gate-accounting-for-the-embeddings).
Subtracting weights of magnitude $O(\sqrt{m+p})$ in a local
block costs $O(\log(m+p))$ extra guard bits. All public
polynomial normalizations may be enlarged to safe powers of
two. Signal tests use phase estimation for a known polynomial
gap and logarithmically many repetitions to reduce error.
Give each composed block a sufficiently small inverse-polynomial
share of $\epsilon/m$ and synthesize the final elementary gates
with the same additive hybrid accounting. For nested tests
replace the inner ideal clean calls on the reducing signal
spaces specified above. A failed projection may leave those
spaces on its work branches. In a block encoding retain such
branches with fresh flags and control subsequent calls on
success, using the literal physical inverse to undo the block.
The singular-pair argument uses only the clean matrix corner
and its adjoint on the promised subspaces.

More explicitly, write $W$ for an implemented block unitary,
$P_0,Q_0$ for its clean input and output projectors and $U_0$
for the ideal map between the two legal spaces. Suppose
$Q_0 W P_0$ and its adjoint are within $\eta$ of
$sU_0$ and $sU_0^\dagger$ on the two respective promises, with
$0<s\le1/2$ after thinning. For an ideal input $v$ and $w=U_0v$,
the reflections about $P_0,W^\dagger Q_0W$ act on $v,W^\dagger w$
by their ideal two-dimensional coefficients to vector error
$O(\eta)$ on each vector. For example $P_0W^\dagger w=sv+O(\eta)$
and $W^\dagger Q_0Wv=sW^\dagger w+O(\eta)$. The ideal coefficients
remain bounded by a constant because the ideal Gram matrix of this
pair has minimum eigenvalue at least $1/2$. Thus $r$ amplification
rounds incur $O(r\eta)$ error irrespective of the failure action.
For a spectral test on a reducing signal space the same estimate
applies simultaneously to an orthonormal set of singular pairs,
using the operator bounds on their spans and the same Gram lower
bound. On the null space the ideal reflections preserve the input
line. This justifies nested tests to polynomial precision without
an extension hypothesis on the physical unitaries.

The stream uses $m$ local steps with reusable work plus the
path, counts, external spin and optional terminal expansion. This proves
(1), including a reference system and the reverse on its image.
The polynomial in height can be large. At polylogarithmic height
the bound removes the exponential-height loss of the former
dense carry. It leaves balanced height and the additional
couplings for the unrestricted Young transform open.

The [dense reference](../../../experiments/shifted_readout.py) and
[split tests](../../../tests/test_shifted_readout.py) verify the
leading coefficients by independent Gram calculations through four
rows. They compare the parity-corrected split and the old Bell
projection on every path of shapes $(3,1)$ and $(4,2)$ against
explicit tensor frames, including a nontrivial ordinary lowering.
The [spectral tests](../../../tests/test_shifted_preconditioner.py)
exercise the weighted arrowheads, the telescope and the shifted
preconditioner. The [oscillator tests](../../../tests/test_shifted_oscillators.py)
check the left and right signs against all signed pair words
on two colors through four sites, and (12) against an independent
binary Schur construction through five sites.
These are checks of components, with no full
finite gate list produced.
