# Scattering with one extra box on every rectangle

Write $A=(r^p)$, $\rho=(r+1,r^{p-1})$, $L=r+p$, $c=r-p$ and
$m=2(pr+1)$. Use **four** external margins $\rho$ in the
[central scattering cell](merge-fusion.md#1-one-scattering-gate-on-a-permutation-of-size-m).
The [ten-channel counterexample](merge-algebra.md) is $p=2,r=1$.
The construction here treats it and its growing family, including
all four amplitudes at each doubled shape.

**Circuit bound in compact coordinates.** For
$g=C\log(m/\epsilon)$ with sufficiently large constant $C$ we
obtain the connection from incoming corners to outgoing corners
with clean operator error $\epsilon$ and proposed gate count
$$
                   \widetilde O(p(p+r)).
$$
This is quasilinear in the number of letters when $p=O(r)$.
It uses the [ordinary marked-box transform](../marks/box-balanced.md)
once, together with a classical permutation and rotations of size
at most four. The four ordinary carrier labels are spectators.
No conversion of a general physical permutation to these labels is
included. The estimate is for the crystalline regime.

The key freedom is to use different transformations at the two ends.
The input corrections will be diagonal. The output corrections include
an evolution on the two copy labels on each side of the square.
These can be computed in small dimension even though the full
crossed matrix has exponentially many rows at $p=r$.

## 1. An explicit operation on the two ends

Write the [crossed array](../recoupling/square-recoupling.md) as
$$
  \begin{array}{cc|c}
   a & e & \rho\\
   b & d & \rho\\ \hline
   \rho & \rho & T
  \end{array}
$$
and let $X$ be the ordinary crossed matrix in the
[compact input convention](../marks/box-walk.md#phase-choices) and
[polar output basis](../marks/box-balanced.md#3-one-predecessor-of-full-rank).
Let $N(\lambda)=\sum_i(i-1)\lambda_i$.
Every input has $a=d$ or $b=e$. Run the following circuit.

1. Apply $(-1)^{N(a)+N(d)}/(s(a,b)s(a,e))$ if $a=d$,
   and $(-1)^{N(a)+N(d)}/(s(a,b)s(d,b))$ otherwise,
   using the squared fork phase $s$ of §3.
2. Apply the [marked crystal permutation](merge-crystal.md). The
   output is $T$ and two row indices for the last box of the
   second child. Each index identifies a path from the common
   rectangular predecessor $\nu$ of the
   [two-box decoder](../marks/box-decoder.md#2-a-common-predecessor-for-both-copies).
   Its second step is in that row. The two paths may differ.
3. At $T$ apply
   $$
              (-1)^{N(T)}\,z_\nu\,(B_T\otimes B_T)
   $$
   using §4. Here $B_T$ has size one or two. Use the unitary polar
   factor for an approximately unitary square block.
4. Apply $X^\dagger$.

The rest of this note derives these instructions. We retain the
phases because superpositions of different input corners and
different total shapes are allowed.

## 2. Three facts about changing a fork

Use the [six fork transformations](merge-six.md) $L^t_{a,b}$,
oriented from the real Hecke multiplicity space to the ordinary
one. Write $q=\exp(-\pi g)$ and
$$
 h(x)=\Im\log\Gamma(1+igx),\quad H(x)=h(x-1)+h(x+1)-2h(x),
 \quad
 E_a(x)=\exp\left(\tfrac i2[h(x)+\sum_{u\in a}H(x-u)]\right).
$$
A summation over a diagram uses its box contents with multiplicity.
$E_a(x)$ is the [edge phase](frame-geometric.md#1-a-two-pulse-target)
for appending a singleton of content $x$ on the right.

**Rotation of three groups.** Replace $((a,b),x)$ by $(a,(b,x))$,
where $x$ is a singleton. In the ordinary representation put
$V=\sum_{i\in a,j\in b}(ij)$ and $W=\sum_{j\in b}(j\,x)$.
These preserve the three child types. Use the connection $\Phi(V,W)$
from $z=0$ to $z=1$ in
$$
       i f'=g(V/z+W/(z-1)) f
$$
with $z^{-igV}$ and $(1-z)^{-igW}$ stripped at the respective
ends. Independent additive scalars in $V,W$ have no effect.
This is the homogeneous transport between the trees.
Put the centers at $0,z,1$, with internal gaps much smaller
than both endpoint cutoffs. The
[flat equation](frame-geometric.md#2-why-one-can-move-the-sites)
gives the displayed residues. An internal spread $s$ changes the
integrated coefficients by $O_m(s/\delta)$ for cutoff $\delta$,
so one can take $s/\delta\to0$. Powers of the separated site
parameter give trivial endpoint phases since the two cross sums
have integer spectra. The same argument applies to rotations
inside a larger tree by keeping outside gaps much larger.
For the geometric argument the last group may also be a cluster,
with $W$ the sum across the last two groups.
The transport is continuous in $g$ down to zero by removing the
two reference propagators on their respective half intervals.

Let $F_g$ denote this map expressed from ordinary left-coupled
coordinates to ordinary right-coupled coordinates, including
the change of frames at the ends. Let $F_q^{\rm real}$ be the
real change of frames at Hecke parameter $q$. Then
$$
 F_g\left[\bigoplus_u L^u_{a,b} E_u(\operatorname{ct}(t/u))\right]
 =
 \left[\bigoplus_v L^t_{a,v} E_b(\operatorname{ct}(v/b))\right]
 F_q^{\rm real}.                                                \tag{1}
$$
Indeed expand the full tree change from Hecke to ordinary labels
first in each set of fork coordinates. The two resulting maps differ
on their ordinary ends by precisely $\Phi(V,W)$. We will square
single-line factors to remove unknown real orientations, or select
whole columns that become coordinate vectors at the crystal.

**Flip.** Let $F_0^{\rm flip}$ and $F_q^{\rm flip}$ interchange
the two factors on LR spaces, using ordinary block exchange and
the normalized longest-element exchange, respectively. Then
$$
    F_0^{\rm flip}\, L^t_{a,b}= L^t_{b,a}\,F_q^{\rm flip}.        \tag{2}
$$
To see this, simultaneously reverse positions and values in
the tree product. Each mirrored cell has the same swap sum
and its hit changes by a constant. On the ordinary Fourier side
reversal acts by two longest permutations. On the Hecke side it
acts by two copies of $Q_t=\rho_q(T_{w_0})/q^{\operatorname{cont}(t)}$,
where $\operatorname{cont}(t)$ is the total content. The square
of the longest word is the product of the multiplicative
Jucys–Murphy elements, by successively peeling the outside
strings in its reduced word. Their eigenvalues are $q^{2u}$
at contents $u$. Thus $Q_t$ is a real orthogonal involution and
conjugates generators to their reversals. Take the same tree on
both axes. Equality of the two tensor squares shows that the
ordinary reversal intertwines its gauge with $Q_t$ on the
mirrored tree up to sign. Continuity from $g=0$ fixes the plus
sign. Apply this also on the two children to obtain (2).

In the crystal convention this exchange has sign
$(-1)^{N(t)-N(a)-N(b)}$ on every single line at sufficiently
small $q$. Here are details of the sign. Conjugating simultaneous
reversal by [signed RSK](../reductions/hecke-crystal.md) gives
evacuation of both tableaux by the RSK reversal symmetry. The
operator bound there implies $Q_t$ is within $O(m^2q)$ of
evacuation up to a common sign. Indeed a tensor square within
$\eta$ of identity forces all pairwise products of eigenvalues
within $\eta$ of one, hence all eigenvalues close to the same
sign. Test the column reading tableau. It spans the alternating
line on its consecutive columns. The reversed lengths have
exactly one alternating line as well. Orient its coefficients
positively on the order that adds each column of height $j$ in
rows $1,\ldots,j$. At $q=1$ the reversal sign is $(-1)^{N(t)}$.
In Schur–Weyl coordinates the highest tensors on the blocks are
the exterior products $e_1\wedge\cdots\wedge e_j$.
Reversing whole blocks preserves their chosen signs and each
internal reversal contributes $(-1)^{\binom j2}$. The highest
vector convention agrees with the positive path above. In the
tensor word $1,\ldots,j$ on each block, the weight at each cut
is the largest possible partition for that prefix among the
vertical-strip paths. Only this path can contribute to that word,
by highest-weight dominance, with positive coefficient by the
single-step convention. At $q>0$ the specified path has nonzero
coefficient by the [signed strip ratios](../reductions/hecke-hooks.md#1-signed-parabolic-restriction).
It is the dominant order as $q\downarrow0$, so the sign persists.
Applying the same argument to both child reversals gives the
claimed exponent. The labels in a one-dimensional crystal space
are unique, and the canonical coordinate overlap fixes the
orientation.

For the incoming ordinary fork into $\rho$, the
[flip sign](../marks/box-walk.md#phase-choices) is constant on
all edges. Consequently if $a=d$ the two reversed pairs together
supply $(-1)^{N(b)+N(e)}$ times the two squared phases by (2).
When $b=e$ the two equal pairs simply give squares. The
crystal sign of the crossed map is
$(-1)^{N(T)+N(a)+N(b)+N(e)+N(d)}$, so the input signs in §1
follow. The output $(-1)^{N(T)}$ remains.

**A rectangular target.** For $a\subseteq A$ pad to $p$ parts and
put $b_0=D(a)=(r-a_p,\ldots,r-a_1)$. Then
$$
 C(a)=(L^A_{a,b_0})^2
  =\exp\left(i\sum_{x\in b_0}
       \left[h(c-x)-h(x)+\sum_{u\in a}H(c-x-u)\right]\right).
                                                                    \tag{3}
$$
A one-dimensional square is independent of the real line orientations.
To prove (3), change a comb to the fork with comb children. In $[A]$
the prefix type $a$ forces the suffix type $b_0$. The transport
preserves this prefix at every rotation by the three-group description,
hence has determinant one on the restricted space. In fact each
$\Phi$ has determinant one by integrating the trace and removing the
two references. The remaining determinant is the product of the
comb phases divided by those of both children, up to a real sign.
Pair the skew suffix paths with tableaux of $b_0$ by rotating and
reversing the order. The suffix contents become $c-x$ in reversed
order, so every ordered internal difference in the edge phases is
preserved. The remaining phase per pair is half the angle in (3).
Squaring determinants proves (3) raised to the dimension of the
child carrier product. The root of unity is constant by continuity
and equals one at $g=0$.

In fact (3) reduces to the single sum
$$
     C(a)=\exp\left(i\sum_{x\in b_0}[h(r-x)-h(p+x)]\right).
$$
The $c-x$ are exactly the contents of $A/a$. Extend the inner
sum over $u$ to all of $A$. The extra pairs on $A/a$ cancel
by oddness of $H$. Telescoping along rows and then columns gives
$h(z)+\sum_{u\in A}H(z-u)=h(z-r)+h(z+p)-h(z-c)$.

## 3. The incoming correction by one rank-one connection

For $s(a,b)=(L^\rho_{a,b})^2$, exchange $a,b$ if necessary to
make $a\subseteq A$, which is possible by the
[one-box duality rule](../marks/box-channels.md#1-inputs-are-length-four-walks).
The square is invariant by (2). Set $b_0=D(a)$. Then $b$ is obtained
by adding a box of some content $y_i$ to $b_0$. Let $Y$ be the list
of addable contents of $b_0$ in its first $p$ rows, and let $Z$ be
$c$ minus the analogous list of $a$. Define
$$
  \omega(t)=h(p)+\sum_{y\in Y}h(t-y)-\sum_{z\in Z}h(t-z).
$$
Then the answer is
$$
 \boxed{\displaystyle
 s(a,b)=C(a)\left(E_A(r)\,E_{b_0}(y_i)^{-1}
                             e^{i\omega(y_i)}\right)^2.}         \tag{4}
$$

Use (1) on $a,b_0,x$ at $t=\rho$. In the right basis the second
residue is $\mathrm{diag}(Y)$. This is a complete indexing by
one-box duality. The sum of swaps with the final singleton has
possible eigenvalues $r,c$ from the removable contents of $\rho$,
and $r$ selects the unique $A$ predecessor. Write $u$ for this
real unit vector. Thus the first residue up to scalars is
$-p uu^\mathsf T$. The spectrum of
$\mathrm{diag}(Y)-p uu^\mathsf T$ is $Z$ by exchanging $a,b_0$.
In particular every component of $u$ is nonzero. Indeed the
two spectra strictly interlace. If $a$ has a constant run on
rows $i$ to $j$, its entries in $Y,Z$ are $c-a_i+j$ and
$c-a_i+i-1$ respectively, and distinct runs have a strict gap.

For completeness reverse the ordinary connection and use
$s=1-z$, starting in $s^{-igy_i}e_i$. If $f$ is the solution,
expand $u^\mathsf T f/(1-s)=s^{-igy_i}\sum_{k\ge0}b_ks^k$.
Then $b_0=u_i$ (here $b_k$ denotes a series coefficient) and
$$
 \frac{b_k}{b_{k-1}}=1-igp\sum_j\frac{u_j^2}{k+ig(y_j-y_i)}
         =\frac{\prod_{v\in Z}(k+ig(v-y_i))}
                 {\prod_{v\in Y}(k+ig(v-y_i))}.
$$
This follows by coefficient matching and the matrix determinant
lemma. The coefficient approaches $k^{-igp}$ times
$u_i\prod_{v\in Y}\Gamma(1+ig(v-y_i))/
\prod_{v\in Z}\Gamma(1+ig(v-y_i))$ with relative error $O(1/k)$.
Multiplying by $1-s$ and stripping $(1-s)^{igp}$ thus contributes
the additional factor $\Gamma(1-igp)$ as $s\uparrow1$, by the
Riemann sum for $x^{-igp}e^{-x}$. Taking the conjugate gives the
phase $\omega(y_i)$ for forward propagation up to a real sign.
All gamma factors are nonzero. Now (1) on the $A$ column, with
the real Hecke overlap divided out in phase only, gives (4).
The circuit never divides by a potentially tiny overlap.

## 4. Two outgoing copies from at most four channels

Fix $T$ and its selected predecessor $\nu$ in §1. There are
$k=1$ or $2$ paths $\nu\nearrow U\nearrow T$ in the
[polar copy convention](../marks/box-decoder.md#2-a-common-predecessor-for-both-copies).
For a path write $i,j$ for the two one-based row numbers and
$u,v$ for the two contents. All $u>c$. Both $v>c$ on the
regular part of the family. On the seam there is one path,
with $u=c+1,v=c$. A path is determined by $j$ at fixed $T$.

**Starting scalar.** Let $\delta$ be the bottom $p$ rows of
$\nu$, $\lambda=D(\delta)$, $n=L-1$ and
$Y=\{\delta_i+p-i\}_{i=1}^p$. Use the functions $A_y,D_x$ of
[the one-particle phase formula](merge-hahn.md#1-a-one-particle-scattering-identity)
with parameters $(2n,n,n)$. Then set
$$
          z_\nu=C(\lambda)^2
             \exp\left(i\sum_{y\in Y}[A_y+D_{n-y}]\right).
                                                                    \tag{5}
$$
This is $(L^\nu_{A,A})^2$ to $O(\operatorname{poly}(m)q)$.
To check, apply the [exterior identity](merge-hahn.md#4-the-time-dependent-exterior-power)
to four unmarked margins. In ordinary total coordinates the
output at $\nu$ concentrates on $X=n-Y$, i.e. the input corner
$\lambda$, with the displayed exponential. The signed reversal
has total sign $(-1)^{\sum Y+\binom p2}=(-1)^{|\delta|}$.
The same sign appears in the crossed crystal permutation,
since $N(\nu)\equiv|\delta|\pmod 2$. The incoming four forks
supply the inverse of $C(\lambda)^2$ by (2)–(3). The two
outgoing real lines have the same orientation and the input
line signs cancel in pairs. Equating the two answers proves (5)
using the operator error of the signed reversal.

**First mark.** Put $d=u-c$, $a_0=d/L$. For $d<L$ set
$$
  w=(\sqrt{(1+a_0)/2},-\sqrt{(1-a_0)/2})^\mathsf T,
  \qquad
  f_u=w^\mathsf T\Phi\left(\mathrm{diag}(-d,d),Lww^\mathsf T\right)e_1 .
                                                                    \tag{6}
$$
Set $f_u=1$ for $d=L$. This is the entry of (1) on $A,B,x$
with $B=A$, from the selected $\nu$ to the coupling $B+x=\rho$.
To see the two-dimensional description, in the order $A,B,x$
let $X_x=(2J_A(x)-cI)/L$ and $X'_x=(2J_B(x)-cI)/L$, using
the transposition sums with $x$. Both square to one. Their
half-sum is diagonal with entries $(u-c)/L$, by the joint
content rule. Their half-difference anticommutes with this
diagonal and has square equal to identity minus its square.
By multiplicity one of the rectangular pair, there is at most
one path of each content. Thus the alternative predecessor is
present exactly at $d<L$. It has opposite shifted content.
The sign of the off-diagonal of $X_x$ may be made positive.
Then $w$ is the normalized projection of the first vector onto
$X'_x=1$. The left residue is the sum between the two rectangles,
hence has diagonal $-u$ up to a constant.

By (1), in this ordinary projected basis $L^U_{A,\rho}$ equals
$L^\nu_{A,A} f_u E_\nu(u)/E_A(r)$ up to the crystalline error.
The Hecke overlap here is $1+O(\operatorname{poly}(m)q)$ since
the appended highest box occupies the top predecessor path.
The coordinate test for this assertion is given below. We want
$L^U_{\rho,A}$ with the first rectangle marked. The ordinary
flip carries the projected line into the $X_x=1$ line with sign
$(-1)^{N(\nu)}$. Indeed on the old pair the block exchange has
this sign by the [parity trace argument](../marks/box-channels.md#3-basis-for-the-two-copies)
applied to two rectangles, where the multiplicity is one.
The Hecke flip contributes $(-1)^{N(U)-N(A)-N(\rho)}$ by (2).
Together these give $(-1)^{i-1}$ since $N(\rho)=N(A)$.

**Second mark.** In the ordinary multiplicity space of $A,B,x,y$
at $T$ allow **all** predecessors $\nu'$ of the rectangular pair
with two subsequent singletons. Call their path basis $e_s$.
There are at most eight paths. Indeed removing two cells must
restore the complementary row sums $2r$ on every opposite row
pair. The affected pairs are prescribed, with at most two orders
and two choices of side at each step. Enumerate and check each.

Form $X_x$ as above separately at each penultimate shape, keeping
the positive off-diagonals. Write $S$ for the last Young swap,
diagonal $1/(v-u)$ and positive off-diagonal between the two
orders at each predecessor. Put
$$
  P=(I+X_x)/2,\qquad
  Q=(I+S X'_x S)/2 .
$$
These commute since they require $A+x$ and $B+y$ respectively
to equal $\rho$ on disjoint groups.

Here is why all the positive signs can be used simultaneously.
With one common ordinary line per old $\nu'$, the $S$ signs are
fixed. The off-diagonal edges of $X_x$ join two $\nu'$ differing
by moving one deleted box to the opposite row in the same pair.
There are no parallel edges since the common penultimate shape
is their union. For two deletions in one row pair the graph is
a subgraph of a three-vertex path. Otherwise it is a subgraph of
a square. It suffices to check a complete square. Its two affected
top rows must both be independently removable at $T$, because
each can be removed together with the opposite bottom row of
the other pair. Hence the two top shifted contents $d,e$ are
positive with $|d-e|>1$. In the commutator of $X_x$ with
$S X'_x S$ take the entry from the order $(d,e)$ to $(-d,-e)$,
using shifted contents. Both off-diagonal flips are necessary,
and both intervening swaps must take their off-diagonal entries.
Each order of the two flips has, apart from its edge signs, the
same nonzero coefficient
$$
 -\sqrt{(1-d^2/L^2)(1-e^2/L^2)
            (1-(d-e)^{-2})(1-(d+e)^{-2})}.
$$
Thus the edge signs agree around the square. Reorienting the old
lines makes every edge positive. The one old line selected at
the start has a common sign on both copies and both sides of the
output.

At each penultimate shape of nonzero $P$ choose one path and
normalize $P e_s$. Use the selected $k$ paths first and for
the other shapes use the positive shifted first content when
available. Write $F$ for the matrix with these columns and
$v_\ell$ for their second contents. There are at most four
columns because the last box lies in one of at most two row
pairs. Each nonzero block of $P$ has rank one. Write $I_*$ for
the inclusion of the selected $k$ paths. Then
$$
 R=\operatorname{polar}(P Q I_*),\qquad
 M=R^\mathsf T F\,
     \Phi\left(-\operatorname{diag}(v_\ell),L F^\mathsf T Q F\right)
       \begin{pmatrix}I_k\\0\end{pmatrix}.
$$
The [predecessor bound](../marks/box-balanced.md#3-one-predecessor-of-full-rank)
gives $(P Q I_*)^\mathsf T(P Q I_*)\succeq I/6$ and identifies
$R$ with the prescribed ordinary output basis. In particular
$M$ is the $k$ by $k$ selected submatrix of $F_g$ on
$\rho,B,y$. The left residue is the center at the penultimate
total up to a scalar, and the right residue is $J_B(y)$.

In the path order at $T$ the required matrix is the polar of
$$
          M\ \operatorname{diag}_{s}
           \left((-1)^{i-1} f_u
                    \frac{E_\nu(u) E_U(v)}{E_A(r)^2}\right).
                                                                    \tag{7}
$$
Indeed apply (1) at the second step. Its selected real Hecke
block approaches $I_k$ in the last-box coordinates. Insert the
first step with the flip. The common factor $L^\nu_{A,A}$ occurs
twice upon taking both sides, hence (5) supplies it without any
square-root convention. Equations (5) and (7) give the output
operation of §1.

**Why the selected Hecke columns suffice.** Use the
[crystal restriction bound](merge-six.md) at each of the constant
number of forks, with a second-child recording for $\rho$ ending
in the extra box, e.g. column reading. Appending a singleton on
the left-associated tree is exact branching. Thus to compare
two associations on a given joint recording it suffices to check
the row of the last box. On the right-associated tree this is
exactly the [marked crystal label](merge-crystal.md), so on the
left it gives precisely the selected $U$. The old coupling
$\rho,A\to U$ has multiplicity one. This proves the second-step
assertion, including the relative orientation of the two columns.

For $A,\rho\to U$ the rank-one calculation of §3 gives the first
step directly, including an alternative to integrating (6). Use
diagonal spectrum $\{-d,d\}$ and rank-one perturbation $+Lww^\mathsf T$,
with perturbed spectrum $\{0,L\}$. Propagate from the first
coordinate to the rank-one vector, as in the reversed equation
of §3 with $p$ replaced by $-L$. Hence
$$
 f_u=w_1\,\frac{\Gamma(1+igL)\Gamma(1+2igd)}
                   {\Gamma(1+igd)\Gamma(1+ig(L+d))},\qquad
 |f_u|^2=\frac{1-q^{2(L+d)}}{(1-q^{2L})(1+q^{2d})}.
$$
This also holds at $d=L$. In particular by (1) the real Hecke
entry has magnitude approaching one. The crystal restriction
estimate identifies each coupling in the joint recording basis
with a positive unit coordinate up to vanishing error. Since
the two vectors have overlap tending to modulus one they must
select the same coordinate. This fixes the positive sign without
a choice of LR filling. It proves the first-step assertion,
with error $O(\operatorname{poly}(m)q)$.

## 5. Cost and checks

There are only a constant number of short path spaces per input.
The diagram sums in (3)–(4) are computable by
[sorted moment scans](frame-geometric.md#6-extracting-an-ordinary-young-carrier)
in $\widetilde O(m)$ gates. For (3) one may also evaluate the
simplified sum directly. The one-particle sums in (5) can alternatively
use tables on $O(L)$ sites and a sorted lookup for the $p$ indices.
All path generation uses scans of the shapes including coherence
over $T$. The smaller matrices require a bounded number of ordinary
arithmetic operations beyond the $\Phi$ evaluations. Nonzero
normalizations for the chosen projected paths are at least inverse
polynomial by the two-by-two formula, and $R$ has a constant
singular-value bound before taking its polar.

For clarity, the constant-dimensional $\Phi$ with residues of norm
$O(L)$ costs $\widetilde O(1+gL)$ gates to evaluate to additive
accuracy $\delta$. Use $s=\log(z/(1-z))$. The generator becomes
$g[(1-z)V-zW]$, with limits $gV,-gW$ at the two ends. Removing
the limiting references and cutting at $|s|=O(\log((2+gL)/\delta))$
costs $O(\delta)$ by the integrated tails. The references are
diagonal or exponentials of scalar multiples of a projector in
the cases used here. Subdivide the finite interval at step
$\alpha/(1+gL)$ for small constant $\alpha$. On complex disks
of twice this radius the logistic function and the rescaled
generator are bounded by absolute constants, as are the local
fundamental matrices by the integral equation along radii.
A Taylor expansion at each step therefore needs logarithmic
degree for inverse-polynomial shares of $\delta$. Its coefficients
follow from $z'=z(1-z)$ and the linear equation by convolution.
Use the scaled step as unit. The rounded local recurrences have
bounded-size coefficients with at most exponential amplification
in the degree times a power of the degree per step, covered by
polylogarithmic guard bits. Exact propagation on the real clock
is unitary, so step errors add. These scalar calculations can be
done reversibly on coherent parameters. A constant-dimensional
unitary can then use controlled two-level rotations.

By (1) the two selected ordinary amplitude matrices, after their
phase corrections, differ from unitaries by at most
$O(\operatorname{poly}(m)q)$. Taking the polar in (7) changes the
error by at most a factor two by the singular value bound. No
small branch of the rank-one computation has been amplified.
The estimate for the crossed crystal map and the error estimates
above give the stated circuit bound by taking $C$ sufficiently
large and the arithmetic errors sufficiently small. The dominant
cost is the ordinary crossed transform.

The [reference calculation](../../../experiments/merge_marked.py)
constructs the physical generator in the ordinary crossed basis
by the content sum, integrates the full connection, then removes
the proposed corrections. The following are operator norm
discrepancies from the marked crystal permutation in a dense
floating-point calculation. The final column uses the polar
factors from (7), so by unitary invariance this is also the
operator norm discrepancy between the proposed unitary and the
full integrated connection.

| $p$ | $r$ | Channels | $g$ | Before polar | Unitary error |
|---:|---:|---:|---:|---:|---:|
| 2 | 1 | 10 | 0.40 | 0.6181 | 0.6211 |
| 2 | 1 | 10 | 1.35 | 0.03353 | 0.03350 |
| 2 | 1 | 10 | 2.35 | 0.001448 | 0.001448 |
| 2 | 1 | 10 | 4 | — | $8.12\cdot 10^{-6}$ |
| 2 | 1 | 10 | 5 | — | $3.51\cdot 10^{-7}$ |
| 3 | 1 | 17 | 0.68 | 0.3795 | 0.3785 |
| 2 | 2 | 24 | 0.68 | 0.3145 | 0.3114 |

For comparison, the [two-column certificate](merge-probe.md)
lower-bounds the error of the single two-particle construction
by $0.0359$ and $0.0493$ respectively at couplings 4 and 5.
The measured unitarity defects in the last two ten-channel
calculations were below $1.2\cdot10^{-9}$. These are numerical
comparisons. The asymptotic guarantee comes from the analysis above.

The [checks](../../../tests/test_merge_marked.py) include independent
integration of the rank-one equation and comparisons with the
two-box Gram matrix. They do not implement the large-size quantum
circuit. The fast bound uses the compact input convention and the
classical crystal map. Neither the general LR problem nor the
unrestricted QFT exponent is resolved by it.

## 6. What is left at finite coupling?

The scalar (5) actually agrees **exactly** with
$(L^\nu_{A,A})^2$ at all $g>0$. To see this, in its proof retain
the real exterior Hecke matrix and the real crossed Hecke
coefficient at the same corner and total. The selected exterior
entry is real analytic on $g>0$ by its finite formula and is
nonzero near infinity by the reversal estimate. Whenever it is
nonzero, the ratio of the squared fork phase to (5) is real,
by the exact crossed formula. This unit-modulus ratio varies
continuously even across isolated zeros since the square removes
any real line orientation. At $g=0$ it equals one. This proves
the stronger equality.

There is also a finite-coupling interpretation of the two-copy
answer. Orient the real Hecke lines continuously from large $g$.
The scalar Hecke flips in (2) remain their initial signs on the
whole positive interval. The first selected real Hecke entry
remains positive by the gamma formula for $|f_u|$. At the second
step use the polar orientation of the $k$ selected Hecke columns
projected onto the right coupling, so that their coordinate block
is positive definite whenever it has full rank. In this gauge
(1) and the positive magnitudes of $f_u$ give exactly (7) after
the following adjustment. Replace each $f_u$ **inside** (7) by
$f_u/|f_u|$ before taking its polar. Indeed the corrected matrix
is then the desired outgoing fork divided by $L^\nu_{A,A}$,
times the positive Hecke block on the right. Its tensor square
with (5) restores the two outgoing forks. This argument does
not require the selected real Hecke matrix to be near identity.

### A uniform bound from monodromy

The full-rank condition always holds. In fact, for the $M$ of §4
we have
$$
 \boxed{\displaystyle
     \sigma_{\min}(M)^2 \ \ge\
     1-\frac{\exp(2\pi g(L-1))-1}{\exp(2\pi gL)-1}
     \ \ge\ \max\{1/L,1-q^2\}.}                                \tag{8}
$$
This also bounds the norm loss on each selected space, independent
of the number of letters, at any fixed positive coupling.

Put $s=2\pi g$, $Z=\operatorname{diag}(v_\ell-c)$ and
$Q_0=F^\mathsf T Q F$ in the second-step left frame. Then
$$
     -Z+L Q_0=rI-J_\rho(y)\preceq LI ,
$$
where $J_\rho(y)$ sums the swaps between the marked first child
and $y$. Indeed $v_\ell$ diagonalizes the sum with both older
children and $LQ_0=J_B(y)+pI$. The least addable content of
$\rho$ is $-p$. Write
$U=\Phi(-Z,LQ_0)$ and $\Pi=U^\dagger Q_0 U$. The scalar shift
of the first residue has no effect on $U$.

Consider the equation of §2 on the punctured complex plane.
In the frame from zero, a positive loop around zero acts by
$e^{-sZ}$ and a positive loop around one by
$U^\dagger e^{sLQ_0}U$. Their product, up to cyclic order,
is conjugate to a large positive circle around both poles.
Its eigenvalues are those of $e^{s(-Z+LQ_0)}$ by the residue at
infinity. For justification, near any of the three singularities
in local coordinate $z$ the fundamental matrix has the form
$G(z) z^{D}$, where $D$ is the residue of the derivative equation
and $G(0)=I$. The series recursion for its $k$th coefficient
inverts $kI-\operatorname{ad}D$, of inverse norm at most $1/k$
in Hilbert–Schmidt norm since $D$ is skew-Hermitian. The analytic
remainder of the coefficient matrix thus gives a convergent
majorant near the puncture. This proves the local monodromy
statement including degeneracies. The frames on the positive
real interval use exactly the stripped phases of §2. A positive
large circle is a negative loop in inverse coordinate, giving
the displayed sign.

The product is similar to the positive Hermitian matrix
$$
 e^{-sZ/2}\big[I+(e^{sL}-1)\Pi\big]e^{-sZ/2}\preceq e^{sL}I .
$$
Consequently $(e^{sL}-1)\Pi\preceq e^{s(LI+Z)}-I$. Every
**unselected** penultimate shape in §4 has $v_\ell-c\le-1$.
Indeed for regular $T$, the one-mark rule for $\rho,A\to U$
requires the top part of $U$ above width $r$ to be one box
larger than the rotated complement of its lower part. Thus every
admissible top removal is already selected, and all bottom
contents are at most $c-1$. On the seam the removal must bring
the bottom back into the rectangle, forcing the single selected
path. Compressing the inequality to the unselected subspace now
bounds the squared norm of the omitted columns of $R^\mathsf T F U$
by the fraction in (8). Its rows are orthonormal, so subtracting
that norm from one proves the first inequality. Convexity of
the exponential and direct division prove the last two bounds.

Thus the remaining finite-coupling operation is the **real
deformed crossed transform** in the indicated gauges. The first
mark has magnitude at least $1/\sqrt2$ by §4. At the second mark
(8) ensures that the exact polar adjustment needs only
logarithmically many extra precision bits. One may also keep
the unnormalized factors in (7) and choose the real Hecke
orientation by the corresponding weighted polar. The orthogonal
change between the two polar conventions leaves the physical
formula invariant when it is applied consistently to $X_q$.
The present circuit uses the crystal limit of $X_q$ and gives
no fast implementation of this remaining operation at fixed $g$.
