# Coherent branching for a growing horizontal strip

15 December 2026. Put $A=(r^p)$, $\rho_j=(r+j,r^{p-1})$,
$L=p+r$, $m=2pr+k$. Consider the [crossed transform](../recoupling/square-recoupling.md)
with
$$
            (R,S,\alpha,\beta)=(\rho_k,\rho_k,A,A).
$$
Both output couplings are $\rho_k\times A$. For these margins a
clean circuit has the bound
$$
       \boxed{\widetilde O\big(\operatorname{poly}(k+1)\,p(L+k)\big)}.       \tag{1}
$$
In particular this is quasilinear in $m$ at balanced aspect ratio
$p=O(r)$ and $k=\operatorname{polylog}(m+2)$. The tilde suppresses
logarithms of the public size caps and inverse operator error. The
argument is a circuit derivation with independent small matrix tests.

The main change from [the one-box circuit](box-balanced.md) is
to keep **every rectangular predecessor and every growth history**.
A single predecessor can have exponentially small weight even in
this multiplicity-free problem. The exact backward law below allows
one to prepare the superposition and erase its entire history with
unit ideal amplitude. The equal-four-strip case has additional
multiplicity spaces, and (1) gives no unrestricted QFT bound.

## 1. Channels and the loss on one fixed path

Pad $T$ to $2p$ parts and require $|T|=2pr+j$. Set
$$
 \gamma_i=T_i-r,\qquad \lambda_i=r-T_{2p+1-i}\quad(1\le i\le p).
$$
Then $c^T_{\rho_j,A}=1$ precisely when $\lambda_p\ge0$ and
$\gamma/\lambda$ is a horizontal strip of size $j$. All other
coefficients are zero. In fact $T/\rho_j$ separates into an upper
$\gamma/(j)$ and a lower $\delta=(T_{p+1},\ldots,T_{2p})$ when
$\delta_1\le r$. The coefficient of $A$ in this product forces
the upper Schur term to be the rectangular complement $\lambda$
of $\delta$. Pieri gives the criterion. If $\delta_1>r$, shifting
the upper piece right until the two pieces are disjoint can only
increase the LR count, since it drops column constraints and keeps
the reading word. The separated coefficient is zero since
$\delta\not\subseteq A$. Shapes outside $2p$ rows are forbidden
by the LR rule. At the input, the two determinant couplings force
$\xi=\eta$. The two remaining couplings are multiplicity free by
duality and Pieri. Each real edge convention occurs twice, so
its signs cancel.

For a stress case allow two strip sizes $k,l$ on **one** output
coupling. Take
$$
       \nu=(r^{2p}),\qquad T=(r+k+l,r^{2p-1}).
$$
The rectangular pair followed by all $k+l$ marks has only one
path through $\nu$. The desired $(\rho_k,\rho_l)$ space also has
one line, since $Q_T(2p)=\det^r\otimes\mathrm{Sym}^{k+l}$ and
the two-block restriction of a symmetric power splits by degree.
Write $(a)_h=a(a+1)\cdots(a+h-1)$. The squared ordinary Specht
overlap of the two lines is
$$
  G_{k,l}=\frac{(p)_k(p)_l}{(L)_k(L)_l}
               \frac{(2p+r)_{k+l}}{(2p)_{k+l}} .              \tag{2}
$$
Indeed the unitary-group projection from the determinant with
$k$ copies of $e_1$ and $l$ of $e_{p+1}$ onto the fully symmetric
marks has squared norm $1/\binom{k+l}k$. The
[one-step placement trace](box-balanced.md#2-asymmetric-exposure)
telescopes to multiply the ordinary overlap squared by
$\Delta_T\Delta_A^2/(\Delta_\nu\Delta_{\rho_k}\Delta_{\rho_l})$.
Here $\Delta_\tau$ is the Specht dimension divided by $|\tau|!$.
The hook ratios are $\Delta_{\rho_k}/\Delta_A=(p)_k/(k!(L)_k)$
and likewise for the other two rows, proving (2). For $p=r$ and
$(k+l)^2=o(p)$ this is $(3/4)^{k+l}(1+o(1))$. Even if $l=0$,
amplifying only the top path incurs exponential cost in $k$.

## 2. Exact probabilities for all predecessors

Fix a legal $T$ at level $j\ge1$. For every positive width
$t_i=\gamma_i-\lambda_i$ form two numbers
$$
        x_i=\gamma_i+p-i+\tfrac12,\qquad
        y_i=\lambda_i+p-i+\tfrac12 .
$$
The intervals $[y_i,x_i]$ are positive, have integer lengths
$t_i$, and are separated from each other by at least one.
Use the list $Z$ of roots $x_i,-y_i$. They stand for removing
from rows $i,2p+1-i$ of $T$ respectively. If $i=1$ and
$\lambda_1=r$ the negative root is a dummy with zero weight.
These are exactly the possible predecessor rows apart from
that dummy. Indeed decreasing $\gamma_i$ or increasing $\lambda_i$
by one preserves the strip inequalities precisely on the stated
positive-width intervals, subject to $\lambda_1\le r$.
For a real root the removed content is $u=z+r-p-1/2$.

Couple the first margin $\rho_{j-1}$ with a singleton $x$ to
$\rho_j$ and then with the other margin $A$ to $T$. Let $w_z$
be its real Specht recoupling coefficient in the order
$(\rho_{j-1},A)$ first to $U=T-\square_u$, then the singleton.
The squared coefficients are
$$
 \boxed{\displaystyle
  h_z=w_z^2=\frac{(z-1/2)(z+L-1/2)}{j(L+j-1)}
                       \prod_{v\in Z\setminus\{z\}}\frac{z+v}{z-v}.}        \tag{3}
$$
Their sum is one. The formula only needs products over at most
$2j$ roots, even when the ambient rank is large.

### A rank-one perturbation of two involutions

On the multiplicity space for these three factors, write $J_B$
for the transpositions between the singleton and positions of
the block $B$, summed over those positions. Define
$$
 E=J_{\rho_{j-1}}-\tfrac12(r-1-p)I,\qquad
 F=J_A-\tfrac12(r-p)I,\qquad a=(L-1)/2,\quad b=L/2.
$$
The Young content rule gives $D=E+F=\operatorname{diag}(Z)$
on the true predecessor coordinates. The possible eigenvalues
of $E$ are $a+j$ on the target line $w$, and $a,-a$ on its
orthogonal complement. These follow from the addable contents
$r+j-1,r-1,-p$, some of which can be absent. Also $F^2=b^2I$.
Adjoin the dummy coordinate if needed with $E=-a$, $F=-b$ and
$w_z=0$. Then
$$
       B=E-jww^\mathsf T,\qquad B^2=a^2I,\quad Bw=aw,
       \qquad H=B+F=D-jww^\mathsf T.
$$

The monic polynomial $R(s)=\det(sI-H)$ is even. To see this,
$H^2$ commutes with $B,F$, and
$HB+BH=H^2+(a^2-b^2)I$. On a positive absolute eigenvalue
$\sigma$ of $H$, write $H$ in its positive and negative blocks.
The diagonal blocks of $B$ are $\pm(\sigma^2+a^2-b^2)/(2\sigma)$
times the identity. The identity $B^2=a^2I$ forces equal block
dimensions unless $\sigma=a+b$ or $b-a$. There is no zero
eigenvalue since $b>a$. The endpoint imbalances must sum to
zero in trace, as $\operatorname{tr}H=\sum_i t_i-j=0$. One unit
of imbalance at $a+b$ needs $2L-1$ at $b-a$, impossible in
dimension at most $2p<2L-1$. This proves the parity.

Put $P(s)=\prod_{z\in Z}(s-z)$, $d(s)=(s-1/2)(s+L-1/2)$,
$m_H(s)=w^\mathsf T(sI-H)^{-1}w$. Using the anticommutator
above, the commutation with $H^2$ and $Bw=aw$ gives
$$
   1+2a m_H(s)=d(s)\, w^\mathsf T(s^2I-H^2)^{-1}w.
$$
The determinant lemma gives $P/R=1-jm_H$. Eliminate the even
resolvent between $s$ and $-s$ to obtain
$$
 R(s)=\frac{d(s)P(-s)-d(-s)P(s)}{2s(L+j-1)}.
$$
Finally $R/P=1+jw^\mathsf T(sI-D)^{-1}w$. Its residue at $z$
is $jh_z$, which proves (3) without assuming any coordinate
of $w$ to be nonzero.

## 3. A spectral estimate uniform in the rectangle dimensions

The factor $z+L-1/2=2p+u$ matters. For each true branch
$$
 \frac{1}{j(j+2)(j+1)^2}\ \le        \frac{(L+j-1)h_z}{2p+u}\ \le\ (j+1)^2.                \tag{4}
$$
Combine $z$ with its partner from the same interval in (3).
The remaining prefactor in the middle of (4) is
$(t_i/j)|z-1/2|/(x_i+y_i)$, between $1/(j(j+2))$ and one.
For the other intervals one has a product of endpoint distance
ratios to $z$ on the original and reflected intervals. On each
side of $z$ the distances are positive integers with disjoint
interval interiors. For disjoint distance intervals of total
length at most $j$, the product of far over near distances is
at most $j+1$ by packing them consecutively starting at one.
Use this once for each signed family, taking just the factors
larger than one for the upper bound and the reciprocals of
those smaller than one for the lower. Within each family the
factors larger than one lie on the same side of $z$, and so do
the factors smaller than one. This proves (4).

At fixed old $U$ let $q_c=\Delta_{U+\square_c}/\Delta_U$ at
addable contents and put $\widetilde q_c=(2p+c)q_c$, omitting
a forbidden row of length index $2p+1$. Then
$$
              \sum_{c\ne u}\frac{\widetilde q_c}{(c-u)^2}
                          \le \widetilde q_u.                 \tag{5}
$$
Use the [hook-ratio rational function](box-balanced.md#4-a-spectral-estimate-at-each-requested-content)
$F_U(s)=\sum q_c/(s-c)$ including the new row. The function
$(s+2p)F_U(s)=1+\sum\widetilde q_c/(s-c)$ has interlacing
zeros and poles. The extra zero $-2p$ lies left of all poles
or cancels the leftmost pole. For $g(s)=(s-u)(s+2p)F_U(s)$,
$g(u)=\widetilde q_u$ and $g''(u)=-2\sum_{c\ne u}\widetilde
q_c/(c-u)^2$. The log derivative calculation in that proof
gives $g''(u)/g(u)\ge-2$ by alternation on each side of $u$.

Attach $e_1$ in the first right colour to the old normalized
highest vector. The squared CG projection to content $c$ is
$$
     b_c=\frac{\Delta_{\rho_{j-1}}}{\Delta_{\rho_j}}q_c h_c,
$$
with $h_c$ obtained from (3) at the corresponding new total,
or zero for a missing channel. This is the one-letter placement
trace, since the Cartan embedding of the marked highest vector
just appends $e_1$. Equations (4) and (5) imply
$$
        \sum_{c\ne u}\frac{b_c}{(c-u)^2}
                 \le j(j+2)(j+1)^4 b_u.                       \tag{6}
$$
This absorbs a possibly small lower-row factor in the spectral
measure. A minimum bound on the raw $h_z$ independent of $L$
would be false.

## 4. Compact symmetric edges and a one-step cup

Use the [loose-letter construction](box-walk.md). At a
marked edge with $a,b$ as corner shapes and $h$ loose letters
the bent path space is now
$$
 \operatorname{Hom}(Q_b,Q_{a^\vee}\otimes
       \mathrm{Sym}^j V\otimes(V^*)^{\otimes h}),\qquad
 a^\vee_i=r-a_{p+1-i},\quad V=\mathbb C^p .
$$
Replace the initial single up step by $j$ up steps symmetric
under their Young adjacent swaps. The normalization multiplier
on bending is $\sqrt{\dim(\mathrm{Sym}^j V)/\dim Q_b}$.
All path exchanges and oscillator formulas apply to this
expanded word. In the derivation of the transferred oscillator
block the external dimension cancels against the normalized
external trace. Each word has length $O(k+1)$, and its integral
weights stay within $O(k)$ boxes of the original corner or its
reflected dual. Thus one block of a right JM sum, including any
earlier loose letters by explicit swaps, has normalization
$O(L+k)$ and costs $\widetilde O(p\operatorname{poly}(k+1))$.
The same bound on gates applies to exposing one slot before
any amplitude amplification. In particular the mixed exchanges
are the same degree-one interlacing transforms as before.

Here is a direct symmetric-path isometry. For an initial shape
$\sigma$ and endpoint $\tau$ of a horizontal $j$-strip let
$X_i=\tau_i-i$, $S_i=\sigma_i-i$ on the positive-width rows.
The law of its last row is
$$
   f_i=\frac{X_i-S_i}{j}\prod_{d\ne i}
                              \frac{X_i-S_d}{X_i-X_d}.        \tag{7}
$$
The intervals are disjoint and ordered, so these are positive.
They sum to one by the expansion at infinity of
$\prod_i(s-S_i)/(s-X_i)$. Recurse on the smaller endpoint
using positive square roots. For the two possible orders of the
last two distinct boxes, the squared weight for ending in $i$
divided by that for ending in $d$ is
$(X_i-X_d+1)/(X_i-X_d-1)$. This follows by canceling the factors
of (7). It is exactly the ratio in the positive $+1$ eigenvector
of the Young swap. Equal-row swaps act as one. This proves the
claim for every adjacent swap by recursion and the symmetric
line is unique by Pieri. The argument permits a common shift of
all parts, so it works also for negative weights. Preparing and
unpreparing (7) gives a direct symmetric projector with polynomial
cost in $j$ and a linear scan in $p$ up to logs. The projector
uses the endpoints and leaves the remaining path untouched.

To grow a marked edge from $j-1$ to $j$ while appending a new
loose letter in that colour, insert the ordinary normalized cup
of [the compact walk](box-walk.md#3-exposing-a-physical-pair-and-testing-a-rectangle)
just after the $j-1$ up steps and before the previous down
steps. Project the $j$ up steps to the symmetric subspace. The
squared norm of this projection on the entire source is
$$
          \frac{\dim\mathrm{Sym}^j V}
                    {p\dim\mathrm{Sym}^{j-1}V}
                =\frac{p+j-1}{pj}\ge\frac1j.                 \tag{8}
$$
Indeed the cup traces the new fundamental against $I/p$ and
the symmetric projector has scalar partial trace on
$\mathrm{Sym}^{j-1}V$ by equivariance. Its trace determines the
scalar. After division by the known amplitude the map is the
Cartan embedding on the unbent edge, appending a first coordinate
on the highest vector. This follows also by taking its adjoint
on the symmetric-power legs, where the last tensor factor is
split off by the usual isometric inclusion. The identity cup
and positive symmetric embedding fix the phase. Exact ideal
amplification uses $O(\sqrt j)$ iterations by attenuation to a
known Grover amplitude with constant slack. Test the source by
the legal shorter path and zero work. The resulting isometry
and its inverse give the seed projector directly, even with
arbitrary previous down steps. No earlier state preparation
is used inside this projector.

## 5. Summing all paths coherently

Let $K$ be the stated transform and $T_j$ the total at level
$j$. The following construction implements $K^\dagger$.

First define an analysis isometry $D$ on the four-corner space.
Expose one slot on level $j$ and on the left require the marked
colour and undo the cup (8) to get the shorter marked edge.
Leave the right half live. As in the
[asymmetric exposure](box-balanced.md#2-asymmetric-exposure),
the successful block in total coordinates has entries
$$
   \sqrt{\frac{\Delta_{\rho_{j-1}}}{(2pr+j)\Delta_{\rho_j}}}
                         \, w_z
   =\sqrt{\frac{j(L+j-1)}{(2pr+j)(p+j-1)}}\,w_z              \tag{9}
$$
times the right inverse CG embedding. The old left type
$\rho_{j-1}\times A$ has multiplicity one, all $w_z$ together
have squared norm one, and the right embeddings separate total
labels orthogonally. Earlier loose right letters are spectators.
Thus the scalar is independent of the source, even on the
intermediate valid spaces. Amplify each step separately with
$O(p+1)$ iterations, since the inverse squared amplitude is
at most $2p^2+1$ by $p+j-1\le pj$ and $L+j-1\ge r$.
Use the shorter edge projection directly at each step.
No amplification calls the preceding exposure. At the end,
in a notation for vectors with the right inverse CG path,
$$
 D K^\dagger|T_k\rangle=
   \sum_{T_0\nearrow\cdots\nearrow T_k}
          \left(\prod_{j=1}^k w_{z_j}\right)
            |T_0;u_1,\ldots,u_k;T_k\rangle .                 \tag{10}
$$
Here $T_0$ is the rectangular total and $u_j$ the content of
$T_j/T_{j-1}$. The ket is in the compact basis, with no readable
$T_0$ or path registers. Its right side is the unit highest
vector of $T_k$ embedded in the $T_0$ module with $k$ loose
letters along the indicated path.

To prepare (10) from $T_k$, compute the predecessor history
backwards using the positive square roots of (3). Store $T_0$
and the ordered contents. These recover every $T_j$ by unique
addition, so erase all duplicate labels. Run inverse rectangular
[exterior Hahn](../recoupling/hahn-circuit.md) on $T_0$ to obtain the two
paired rectangular vectors in corner coordinates. Then, for
$j=1,\ldots,k$, perform the following operations on the right.

1. Apply the normalized cup (8), treating the new loose letter
   as the first down step of its colour. Its JM operator is the
   sum over the old symmetric slots and **all** earlier loose
   letters. Filter to the requested $u_j$ using the
   [shifted kernel transfers](box-balanced.md#5-coherent-preparation-without-an-inverse-overlap-penalty).
   The seed projector is the range test for this one cup.
   It acts as the shorter-type projector on the earlier slots
   including the earlier loose letters, with the new letter
   attached. It commutes with their permutations, preserving
   every previous JM label and the old total. In the fixed
   prior path sector it has one line by §1. The new JM also
   preserves these sectors.
2. The normalized transfer carries the seed to its projected
   unit vector with positive normalization. The one-letter
   placement identity therefore supplies exactly the missing
   sign $w_{z_j}/|w_{z_j}|$. By (6) the last squared overlap
   in the shifted construction is at least
   $1/(1+j(j+2)(j+1)^4)$. The singular-value cutoff can be
   chosen uniformly at inverse polynomial in $k+1$. The
   earlier shifts retain the same constant overlaps. The cost
   per letter is $\widetilde O(p(L+k)\operatorname{poly}(k+1))$,
   including the final polar transformation. Successive
   shifts use their own directly encoded projectors.

After all transfers the ordered right JM eigenvalues erase
the recorded contents by coherent subtraction and inverse
readout. They commute on the right, and their spectra remain
integral. This is the entire history erasure. The state is
exactly (10) in the ideal construction. Apply $D^\dagger$,
which returns clean work with certainty on that image. This
explains why the amplitude in (2) never has to be inverted.

### Precision, resources and scope

The rectangular call costs $\widetilde O(pL)$, all left steps
together cost $\widetilde O(p^2\operatorname{poly}(k+1))$, and
all right steps and history erasure together satisfy (1).
Use public caps on $p,L,k$ for coherent sizes, with the same
aspect-ratio binning as in the balanced one-box circuit if needed.
The products in (3) and (7) have at most $2k$ rational factors
of logarithmic bit length each. They can be computed exactly by
reversible integer arithmetic with $O((k+1)\log(m+2))$-bit
products, dropping dummy entries by integer tests. Conditional
square-root rotations can use absolute probability errors
quadratic in the allocated amplitude tolerance. The scans,
constant-depth nesting of polar or amplitude amplification
routines, Hamiltonian simulations, clean-work tolerances and
gate synthesis follow [the balanced error accounting](box-balanced.md#7-resources-errors-and-limitations),
now with a polynomial factor in $k+1$ in the operation count.
The number of calls grows polynomially because each step has
its own directly implemented source test. Hybrid error bounds
use the full coherent circuit, including inverse calls.

The [reference](../../../experiments/strip_gram.py) and
[tests](../../../tests/test_strip_gram.py) compare (2) and (3) with
independent signed skew Young subductions, check (7) against
adjacent swaps, and exhaustively check support, (4) and the
weighted spectral estimates on small products. A signed test
compares all histories with a single permutation of all marks.
The [general transport tests](../../../tests/test_mark_transport.py) also
recover (3) from the symmetric external copy in the full path
model. These checks do not simulate a compiled finite-gate
circuit. The restriction to one strip per output coupling is
essential in this argument. With two positive strips the
target eigenspace in §2 can have rank greater than one, and
the projected right branch need not determine a unique copy.
