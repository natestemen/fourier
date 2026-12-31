# What changes at the first repeated coupling?

The [central cell](merge-fusion.md#1-one-scattering-gate-on-a-permutation-of-size-m)
has an exact [exterior-power solution](merge-hahn.md#4-the-time-dependent-exterior-power)
on rectangular margins. For four copies of $(2,1)$ there are ten
channels. The only nontrivial single exterior power of this
dimension, up to particle-hole exchange, is two particles on
five sites. Here is a test of that proposal **on the final gate**.

Let $\mathcal E$ consist of all unitary conjugates of
$\bigwedge^2 U$ for $U\in U(5)$. This allows a different basis
and a different one-particle operator at every coupling. Overall
phases are included. On the ten channels we have
$$
 \boxed{\displaystyle
 \liminf_{g\downarrow0}\frac{\operatorname{dist}_{\rm op}(J(g),\mathcal E)}{g}
 \ \ge\ \frac{\sqrt{\gamma^2+\pi^2/4}}{92} }                    \tag{1}
$$
where $\gamma$ is Euler's constant. In fact $J(g)\notin\mathcal E$
outside a discrete set of real couplings. This leaves open
products of different encodings, different input and output
isometries, and approximation at large $g$. It is a restriction
on one ansatz. It gives no asymptotic lower bound for the QFT.

## 1. A symmetry that does survive

For four equal self-transpose margins $\rho$ of size $k$, let
$H$ count hits and $K$ sum the transpositions. On permutations
of $2k$ letters let $B$ multiply by the permutation sign and
then swap the position halves. It is real orthogonal and satisfies
$$
 B^2=(-1)^k I,\quad B(H-kI/2)B^{-1}=-(H-kI/2),\quad
 BKB^{-1}=-K .
$$
The same negation holds for the equal-hit part $K_0$. The
constant shift of $H$ disappears against the reference at
infinity. In particular both the evolution with centered hit
and its two reference propagators preserve the complex bilinear
form with matrix $B$. For a real symmetric generator $A$ in the
display, $A^\mathsf{T}B+BA=0$.

This descends to the multiplicity space. In a real orthogonal
model let $D$ intertwine $\rho$ with its sign twist. Such a map
exists by transposition of the diagram, and $D^2=\pm I$ by
Schur's lemma and orthogonality. The external factor of $B$ is
$D^{\otimes4}$ followed by interchange of the two position
carriers. This factor squares to one. After removing it, the
remaining matrix $b$ is real orthogonal with $b^2=(-1)^k I$.
Thus $J^\mathsf{T} b J=b$ on the multiplicities. In a suitable
unitary basis the constraint is orthogonal for even $k$ and
compact symplectic for odd $k$.

## 2. An eight-dimensional active summand

Take $k=3,\rho=(2,1)$. The
[ten-channel count](../recoupling/crossed-hahn.md#6-what-is-still-missing-for-the-full-qft)
has hit dimensions $1,4,4,1$. At hits one and two each of the
two size-two corners can independently be a row or a column.
There is one line in $\ker K$ at each of these two hits, hence
two channels on which the connection is the identity.

The remaining eight dimensions have the following rational
matrices in a common, orthogonal but unnormalized basis.
Put $A=2H-3I$, $D_0=\mathrm{diag}(-2,0,2)$,
$v=(9,18,9)^\mathsf{T}/4$, and let $\mathbf 1$ have length three.
Then
$$
 A=\mathrm{diag}(-3,-I_3,I_3,3),\quad
 K=\begin{pmatrix}
 0&v^\mathsf{T}&0&0\\
 \mathbf 1&D_0&C&0\\
 0&C&D_0&\mathbf 1\\
 0&0&v^\mathsf{T}&0
 \end{pmatrix},\qquad
 C=\frac14\begin{pmatrix}1&6&9\\3&-6&3\\9&6&1\end{pmatrix}.
$$
For an exact construction, project each of the four $S_3$
actions by $(1+(12))/2-\sum_{\sigma\in S_3}\sigma/6$. This
selects the line fixed by $(12)$ in the standard representation.
Project delta functions in lexicographic order and retain a
basis at each hit. Sum all fifteen position swaps. At each
extreme take the first projected vector scaled to primitive
integer entries. To get its three neighbors, apply $K$ and
take the three spectral projections of $K_0$ at $-2,0,2$.
Their squared norms relative to the extreme are the entries
of $v$. The [exact computation](../../../experiments/merge_algebra.py)
checks invariance and gives the matrices above directly on
permutations, with no choice of LR coefficients.

On this summand $iA,iK$ generate the full compact symplectic Lie
algebra of dimension 36. The form of §1 restricts nondegenerately
because it preserves the two exceptional lines as a pair and
their orthogonal complement. Equivalently, in the displayed
basis a skew form has top-right entry $-4$ and the upper middle
off-diagonal block $\mathrm{diag}(9,18,9)$ with columns reversed.
This bounds the complex dimension by $4(2\cdot4+1)=36$.
For a reproducible lower certificate, reduce $A,K$ modulo 101,
close their linear span under brackets with both generators
and row reduce after each insertion. The [rank test](../../../tests/test_merge_algebra.py)
gives 36 pivots, so the rational and complex ranks are at least
36. Multiplication by $i$ leaves the complex span of Lie words
unchanged, and the real algebra lies in the compact form.
This rules out a common lift of the two generators from
$\mathfrak u(5)$, of dimension 25. The endpoint needs a separate
argument because only one time profile is requested.

## 3. A spectral test on the final gate

For any finite central cell write $K_1=K-K_0$. In an orthonormal
hit basis set $\Delta=H_{ii}-H_{jj}$ for an entry $ij$. Then
$$
 \frac{J'(0)_{ij}}{i}
  =\left(-\gamma+\frac{i\pi}{2}\operatorname{sgn}\Delta\right)
       (K_1)_{ij}.                                                \tag{2}
$$
Indeed truncate the connection to $r<\tau<R$ with both reference
phases included and differentiate at zero. The equal-hit terms
cancel. On the other entries, up to terms vanishing with $r$,
the multiplier is
$$
 \log r+\int_r^R e^{i\Delta\tau}\frac{d\tau}{\tau}.
$$
Each nonzero $\Delta$ contributing is $\pm1$. The limit follows
by adding a damping $e^{-a\tau}$ and using the constant term
$-\gamma-\log(a-i\Delta)$ of
$\Gamma(s)(a-i\Delta)^{-s}$ at $s=0$, then sending $a\downarrow0$.
The oscillatory integral tails are uniformly $O(1/R)$ by parts.

For justification of differentiation and later continuation,
the truncated matrices converge locally uniformly in a complex
neighborhood of each real $g$. At zero, removing $\tau^{-igK}$
leaves an integrable generator of norm $O(\tau^{-d})$ for
$d=2|\Im g|\max(1,\|K\|,\|K_0\|)<1/4$. At infinity remove
$e^{-i\tau H}\tau^{-igK_0}$. Each entry of the remaining
generator in a common eigenbasis is a constant times
$e^{\pm i\tau}\tau^{-1+ig\delta}$ for an eigenvalue difference
$\delta$ of $K_0$. Its tail primitive is $O(\tau^{-1+d})$ by
parts. For the equation $Y'=L Y$, use $Y=(I+P)Z$ with
$P(\tau)=-\int_\tau^\infty L$. The new generator
$(I+P)^{-1}LP$ is $O(\tau^{-2+2d})$, uniformly integrable on
compact parameter sets. This proves local holomorphy, including
at zero coupling.

Write $c=\sqrt{\gamma^2+\pi^2/4}$. The two multipliers in (2)
are conjugates, so diagonal conjugation by $e^{i\theta H}$ for
a suitable $\theta$ identifies $J'(0)/i$ with $cK_1$. On the
active summand the characteristic polynomial of $K_1$ is
$$
 (z^2-9)(z^2-4)((z^2-3)^2-16z^2).
$$
Including the two exceptional lines, the first-order eigenphase
slopes divided by $c$ are therefore
$$
 S=\{0,0,\ \pm2,\ \pm3,\ \pm(\sqrt7+2),\ \pm(\sqrt7-2)\}.
$$

**The obstruction.** Label ten numbers by the pairs of five
vertices. If $s_{ij}=a_i+a_j$ then for any four distinct indices
$$
                   s_{ij}+s_{kl}=s_{ik}+s_{jl}.                  \tag{3}
$$
Conversely these identities imply additive labels. The quantity
$(s_{ij}+s_{ik}-s_{jk})/2$ is independent of the two other
vertices by (3), and gives $a_i$.

No labeling of $S$ has this property. Otherwise, writing
$p_j=\sum_i a_i^j$, the $j$th moment of pair sums equals
$(5-2^{j-1})p_j+\frac12\sum_{l=1}^{j-1}\binom jl p_l p_{j-l}$.
The vanishing odd moments force $p_1=p_3=p_5=0$. Newton's
identities make the five roots symmetric, hence they are
$0,\pm a,\pm b$ with $a>b>0$ by the zero multiplicity.
The positives would be $a+b,a,b,a-b$. The largest minus
the second largest must be present. Here that difference is
$\sqrt7-1$, absent from $S$.

In every labeling a failed relation has magnitude at least
$1/23$. Its value is $u+v\sqrt7$ for integers $|u|\le12,|v|\le4$,
and the nonzero integer norm has magnitude at least one.
For a best approximant $W\in\mathcal E$, $\|W-I\|=O(g)$ since
the identity competes. Its eigenvalues admit pair-product
labels, so their small principal arguments obey (3) exactly.
The eigenvalues of $(W-W^\dagger)/(2ig)$ consequently obey
(3) up to $O(g^2)$ by the sine expansion. The corresponding
Hermitian part of $J$ has spectrum $cS+O(g)$ by (2). The sorted
eigenvalue discrepancy is at most $\|W-J\|/g$ by the Hermitian
perturbation inequality. Applying this to four entries proves (1).

Finally take the product over all labelings of the eigenvalues
$z_{ij}$ of $J$ of the quantities
$\sum |z_{ij}z_{kl}-z_{ik}z_{jl}|^2$ over distinct indices.
It is a symmetric Laurent polynomial on the unit circle since
conjugation is inversion. Thus it is real analytic in $g$ by
the characteristic coefficients, including through degeneracies.
It vanishes on $\mathcal E$. The same small-argument argument
with $W=J$ shows it is nonzero for every sufficiently small
positive $g$. Its zeros are isolated, as claimed.

The [checks](../../../tests/test_merge_algebra.py) also compare
(2) to a centered difference of independently integrated
connections. The ordinary [marked-box circuit](../marks/box-balanced.md)
is consistent with this obstruction. It uses additional
isometries and projections. An analogous treatment of both
ends of the scattering problem is given in the subsequent
[marked scattering construction](merge-marked.md). The
[two-column test](merge-probe.md) also extends the obstruction
to a large-coupling regime with different endpoint rotations.
