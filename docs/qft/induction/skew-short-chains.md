# Signed skew words with short consecutive chains

15 December 2026. In the [signed strip convention](skew-batching.md#1-input-and-a-telescoping-estimate)
let $D$ be a set of $k\le H$ distinct integer directional contents in
$[-n,n]$. Assume a public upper bound $1\le w\le H$ on the length of a
consecutive run in $D$. Write $U$ for the remaining set. The next
letter $x$ has probability $q_U(x)=A_x(U)/|U|$, where
$$
 A_x(U)=\prod_{y\in U\setminus\{x\}}\left(1-\frac1{x-y}\right)
 \quad (x\in U),\qquad A_x(U)=0\quad(x\notin U).
$$
In particular the predecessor of $x$ must have disappeared. Let
$p_D(\pi)$ be the probability of the entire ordered deletion word.

**Claim.** There is a bounded-arity preparation
$$
 |D,0\rangle\ \longmapsto\
 |D\rangle\sum_\pi \sqrt{p_D(\pi)}\,|\pi\rangle|0_{\rm work}\rangle
 \qquad\text{in}\qquad \widetilde O\big(H(w+1)^3\big)
$$
gates to clean vector error $\epsilon$. The tilde hides powers of
$\log(2(n+H+1)/\epsilon)$. In particular the bound is quasilinear
for polylogarithmic $w$, even with as many as $H$ different chains.
Controls on a legal $D$, its size, and a reference system are allowed.
The empty input needs no steps. The usual inversion sign, if required,
can be attached by sorting the labels with a parity bit and reversing
the sort. This is a bound for the signed word state. It gives no
new gate bound for the general mixed crossing or for the full QFT.

The approach uses a continuous-time estimate only for analysis.
The physical computation uses bounded binary tapes, batched sums of
residues, and a deterministic iteration of the discrete choices.
The proof of the maximum-rate estimate is included, since a bound
on the *initial* distribution alone would not justify this batching.

## 1. A maximum-rate bound on the random trajectory

For $\operatorname{Im} z>0$ put
$$
 P_U(z)=\prod_{x\in U}\left(1-\frac1{z-x}\right)
       =1-\sum_x\frac{A_x(U)}{z-x}.                            \tag{1}
$$
The partial fractions follow by taking residues. They are nonnegative
in the indicated minus-sign convention, and sum to $|U|$ by expansion
at infinity. Run the process that deletes $x$ at rate $A_x(U)$. Its
embedded chain is exactly the desired word law. The waiting times
are independent of the word, because their total rate depends only
on the remaining size. Thus the size at time $t$ has law
$\operatorname{Bin}(k,e^{-t})$, as in the independent rate-one
death process.

Put $W=w+1$, let $L$ be a sufficiently large integer multiple of
$\lceil\log(2(n+H+1)/\epsilon)\rceil$, and set $Y=10^7 W^2 L$.
At a fixed $z=a+\mathrm iY$, write $P_t=P_{U_t}(z)$ and take the
logarithm $\ell_t$ as the sum of logarithms of the factors in (1).
Its imaginary part is
$$
  \sum_{x\in U_t}\int_x^{x+1}
        \frac{Y\,du}{(a-u)^2+Y^2}\ \in [0,\pi].
$$
At time zero the upper bound improves to $\pi-1/(4W)$ for integer
$a$. In $[a,a+Y]$ at least $Y/(2W)$ unit intervals are missing,
because every block of $W$ consecutive integers has a hole. The
integrand on this interval is at least $1/(2Y)$.

Deletion of $x$ changes $\ell$ by
$b_x=-\log(1-1/(z-x))$. The convergent series gives
$$
 |b_x|\le 2/|z-x|,\qquad
 |b_x-1/(z-x)|\le 1/|z-x|^2 .
$$
Compensating the jumps by their rates yields
$$
 \ell_t=\ell_0+\int_0^t(1-P_s+e_s)\,ds+M_t,\qquad
 |e_s|\le \operatorname{Im}P_s/Y .                            \tag{2}
$$
Here $M$ is a complex martingale. The conditional variance rate of
either coordinate is at most $4\operatorname{Im}P_s/Y$, since
$\operatorname{Im}P_s=Y\sum_x A_x(U_s)/|z-x|^2$.

For detail, stop at the first time
$I_t=\int_0^t \operatorname{Im}P_s\,ds$ reaches 6. Up to this time
each real coordinate of $M$ has jumps of magnitude at most $2/Y$
and integrated conditional variance $V_t\le24/Y$. For either
sign of that coordinate, denoted $B_t$, and $0\le\theta\le Y/2$,
$\exp(\theta B_t-\theta^2 V_t)$ is a nonnegative supermartingale.
Indeed its conditional drift divided by its current value is the
sum over jumps of the rate times
$e^{\theta b}-1-\theta b-\theta^2 b^2\le0$ for the real jump $b$.
This calculation uses only the exponential holding times of the
finite chain. Stop also at $B_t\ge d$ and take expectations, first
on a finite time horizon and then increasing that horizon. With
$d=1/(200W)$ and $\theta=dY/48$, the probability either coordinate
ever exceeds $d$ in absolute value before or at the stop is at most
$4\exp(-d^2Y/96)\le4e^{-L}$.

On the complementary event the stop at 6 is impossible. Taking
imaginary parts of (2) there would give
$0\le\operatorname{Im}\ell_t\le\pi-6+6/Y+d<0$.
Consequently, for all times,
$$
 E_t=M_t+\int_0^t e_s\,ds,\qquad |E_t|\le3d.
$$
Exponentiate (2), then differentiate $\exp(\int_0^t P_s\,ds)$
almost everywhere and integrate. This gives the pathwise identity
$$
  P_t=\frac{P_0 e^{t+E_t}}
              {1+P_0\int_0^t e^{s+E_s}\,ds}.                 \tag{3}
$$
The denominator is controlled even near the negative real axis.
Project its summands onto the ray of angle
$\operatorname{Im}\ell_0/2$. The real number 1 projects positively,
and each integrand including $P_0$ projects to at least $1/(20W)$
times its magnitude, by the initial angle gap and $|E_s|\le3d$.
Thus
$$
     |P_t|\le \frac{100 W}{1-e^{-t}}\qquad(t>0).
$$
Taking $a=x\in D$ and using (1) gives
$A_x(U_t)\le Y\operatorname{Im}P_t\le100 WY/(1-e^{-t})$.

For remaining size $1\le m<k$, take $t=\log(k/m)$. The event of
size $m$ at this time has probability at least $1/(k+1)$, since
$m$ is a mode. Conditioning at this time gives precisely the
discrete shape law at size $m$. Union bounding over sites and
sizes proves that, except with probability $4 k^2(k+1)e^{-L}$,
the actual discrete trajectory satisfies simultaneously
$$
   q_*(U)=\max_x q_U(x)
       \le \frac{R}{\min(m,k-m+1)},\qquad
       R=10^{10}W^3 L.                                       \tag{4}
$$
Here $k/[m(k-m)]\le 2/\min(m,k-m)$, and at $m=k$ use $q_*\le1$.
The factor $W^3$ comes from the angle separation in (3) and the
regularization height $Y$. Dropping the short-run hypothesis would
lose that separation.

## 2. Coupling and parallelizing the discrete choices

Encode a coordinate in a fixed binary tree of depth
$h=\lceil\log_2(2n+2)\rceil$ after a common translation. At a node
descend left with probability equal to the conditional mass of its
left subtree. Compare with a fresh uniform fraction per level, using
the same fractions when comparing two distributions. The probability
two descents disagree is at most $4h$ times their total variation
distance. At each common node $v$ the probability of having reached
it together is at most $p(v)$. Multiplying the difference of the two
left probabilities by $p(v)$ gives an upper bound
$|p(v_L)-q(v_L)|+|p(v)-q(v)|$, which sums to at most four times total
variation at one level. A node absent from either distribution has
zero common arrival probability.

For any two nonempty subsets $U,V\subseteq D$, including illegal
prefix guesses, let $b=|U\triangle V|$. Then
$$
  \operatorname{TV}(q_U,q_V)
       \le [\,2+2(1+\log(2H))\,]\,b\,q_*(U).                   \tag{5}
$$
To see this, sum just the mass lost by $q_U$. Missing labels account
for at most $bq_*(U)$. At a surviving label with positive original
mass the ratio of new to old unnormalized weight is a product of
factors $1-1/(x-y)$ for additions and their reciprocals for removals.
Each factor below one loses at most $1/|x-y|$, including a new
blocking predecessor. A reciprocal of zero cannot be needed at an
originally positive site. Drop increasing factors and use
$1-\prod(1-a_i)\le\sum a_i$ for the others. Each changed label
costs at most $2(1+\log(2H))q_*(U)$ by integer spacing. The possible
loss from normalization is at most $b/|U|\le bq_*(U)$. This argument
controls the disagreement using only the true maximum in (4).

Use $C=4h[2+2(1+\log(2H))]$, or a slightly larger integer bound.
At batch start with $m_0$ remaining letters set
$$
 B=\max\left\{1,\left\lfloor
       \frac{\min(m_0,k-m_0+1)}{16(C+1)R}
                   \right\rfloor\right\}.                    \tag{6}
$$
Each slot has its own independent binary tape. Starting with any
guess for each slot, update every guess simultaneously by descending
on the batch-start set minus the **set** of earlier guesses. Ignore
repetitions and labels outside the batch-start set. Use the same
slot tapes on every sweep. These remaining sets are nonempty, and
if $e$ earlier guesses were wrong the symmetric difference from the
true set is at most $2e$. A singleton batch needs one descent.

The set queried by a slot depends only on earlier tapes, even across
all sweeps. With the batch entered at its true starting set, compare
to the true sequential word on these tapes. For a nonsingleton
batch let $Z_i$ be the expected number of disagreements after sweep
$i$. On a true prefix satisfying (4) the next-slot disagreement
bound is $2Ce q_*(U)$, conditional on the earlier tapes. In this
batch the minimum in (4) stays at least half its starting value.
Summing slotwise and adding the bad-prefix probabilities gives
$$
 Z_{i+1}\le\tfrac12 Z_i+
        \sum_{\rm slots}\Pr(\text{the true prefix violates (4)}).
$$
This uses the unconditional estimates on the true process. It
does not condition future tapes on all prefixes being good. After
$O(L)$ sweeps the probability of any wrong slot is at most
$\operatorname{poly}(H,L)e^{-L}$ by (4). Compare each batch at
the first possible discrepancy, so no guarantee is needed after
entering a batch incorrectly.

In any dyadic range of $\min(m_0,k-m_0+1)$ there are
$O((C+1)R)$ starts, including ranges where the batch length is
one. Thus a public $O((C+1)R\log(2H))$ padded batch count suffices.
An $H$-record computation at every sweep of every batch fits the
claimed gate bound. The next section supplies that computation.

## 3. Reading conditional masses for all prefixes at once

This is a circuit issue even for a known probability formula. A
separate scan of $H$ entries per slot would be too costly. All
prefixes of one sweep and all requested cut points in one tree
level are available simultaneously. For a half-integer cut $a$,
$$
 \sum_{x<a} A_x(U)=\frac{|U|}{2}+
       \frac1\pi\int_0^\infty\operatorname{Re}(1-P_U(a+\mathrm i u))\,du .
                                                                    \tag{7}
$$
Indeed each pole contributes the integral of
$(a-x)/((a-x)^2+u^2)$, equal to $\frac{\pi}{2}\operatorname{sgn}(a-x)$.
Two cuts give the mass of any subtree by subtraction.

**A finite quadrature.** To obtain absolute error $\eta$ it suffices
to use $\operatorname{poly}(\log((n+H+2)/\eta))$ values of (1).
For example take all dyadic panels $[v,2v]$ between powers of two
below $\eta/(32H)$ and above $32H(4n+4)/\eta$. The omitted integrals
are bounded using $|a-x|\ge1/2$, $|a-x|\le4n+4$ and $\sum A_x\le H$.
Use a translated coordinate range for which these inequalities hold,
including its padded tree endpoints. Subdivide each panel into 32
equal intervals. On one such interval, for
$g(u)=1-P_U(a+\mathrm i u)$ expanded about its midpoint, the Taylor
remainder after degree $d$ is $O((H/v) 32^{-d})$ by geometric
expansion of each reciprocal. The distance from the midpoint to
each complex pole is at least $v$ and the half-width is $v/64$.
Integrate the interpolant through $d+1$ equally spaced nodes there.
The sum of absolute Lagrange basis values on the unit interval is
at most $d^d\sum_{j=0}^d1/(j!(d-j)!)\le(2e)^d$. The interpolant
reproduces the Taylor polynomial, so the integrated error on the
whole panel is $O(H(2e/32)^d)$. Taking $d$ a sufficiently large
multiple of $\log((n+H+2)/\eta)$ suffices. The nodes and weights
apart from the final $1/\pi$ are rational and computable using
polynomially many bits in that logarithm. Their absolute sizes are
bounded by $2^{\operatorname{poly}(\log((n+H+2)/\eta))}$.

**Batched products.** Evaluate the logarithms in (1) as sums of
$\log(z-x-1)-\log(z-x)$ with both arguments in the upper half-plane.
For a source integer $y$ (a site or a shifted site) use a dyadic
tree covering all coordinates. For each target real part $a$, split
an occupied interval of width $s$ at center $c$ unless
$|a-c|\ge 2s$ or the interval is a singleton. This rule can be
implemented without testing occupancy. At any depth only a constant
number of intervals can require further subdivision, all within
$2s$ of $a$. Thus a target needs $O(\log(2n+2))$ interval records,
with addresses computed from $a$ alone. On an accepted nonsingleton
interval use
$$
 \log(z-y)=\log(z-c)-
       \sum_{j=1}^{d'}\frac{(y-c)^j}{j(z-c)^j}+O(4^{-d'}).
$$
The expansion is on the upper half-plane branch, by continuation
along the interval from $c$ to $y$. Singletons can use direct
evaluation. The required sums are signed moments of the sources.

For a given sweep mark the first time a site is guessed deleted by
sorting on its coordinate and time, ignoring nonmembers. For each
source, emit a positive lifetime record at the start and a cancelling
record just after its first deletion, in every dyadic ancestor and
with the appropriate sign for the two logarithms. Sorting the records
and target requests by interval and time, followed by a segmented
prefix sum, gives all the desired moments. Reverse the temporary
sorts after copying the answers. In particular labels guessed twice
do not give double subtractions, and a guessed deletion **at** a
slot does not yet change its set. The same joins give all set sizes.
One may scale moments by the public interval width or store powers
exactly with $O(d'\log(2n+2)+\log(2H))$ bits and a binary denominator
for half-integer centers. All query counts, bit lengths, target
evaluations and reversible sorting costs per level are
$H\operatorname{poly}(\log((n+H+2)/\eta))$.

For numerical stability, $|P_U(z)|\le1+2H$ at every quadrature
query by (1). Also the product has no zero at a half-integer real
part. Its log magnitude and its unreduced phase can be stored with
polynomially many bits in the indicated logarithm, since each
individual log has that bound and there are at most $2H$ terms.
In fact telescoping consecutive factors, or summing reciprocal
distances to the real part, bounds the absolute log magnitude by
$O(\log(2H))$ for these queries. Small absolute log errors give at
most $O(1+H)$ times that error in the product. Take $d'$ and the
working precision large enough to absorb this factor, the source
count, and the summed absolute quadrature weights. All remain
polynomial in $\log((n+H+2)/\eta)$. Logarithms, arguments and
exponentials can use binary range reduction and convergent series
on fixed compact intervals, with known quadrants for the arguments.
No inverse separation of two nearly equal cumulative masses is
required for a zero test. A positive $A_x$ is at least $1/H$ by
including the closest possible factors below one, at distances
$2,3,\ldots,H$. Compute subtree masses to absolute error below
$1/(8H)$ to distinguish zero and then at the finer precision needed
for ratios. Set exact zero and one thresholds on empty children.
All other conditional ratios have denominators at least $1/H$.

## 4. Finite tapes and clean inversion

Use a public number $b=O(L)$ of independent fair bits for each
level of each slot. Round the conditional left probability to a
multiple of $2^{-b}$ after the preceding calculation, choosing
$\eta$ sufficiently small to give uniform error $O(2^{-b})$ in
each threshold. The positive conditional probabilities are at least
$1/H^2$, so no legal branch is removed. Fix all numerical conventions
as deterministic functions of the remaining set and the cut. In
particular use the same dyadic decompositions, nodes, and exact
integer moments in every evaluation. At zero mass or invalid input
use fixed reversible defaults.

There are two comparisons. Couple the exact real fractions to their
first $b$ bits in the ideal sequential and speculative procedures.
Until the first discrepancy each finite decision differs only if
the ideal fraction lies within $O(2^{-b})$ of its ideal threshold.
For each *ideal* sweep the input set at a slot depends only on
earlier slots, and the current node on earlier levels there. Thus
the current fraction is independent of this threshold, even though
the sweeps reuse tapes. A union bound over the ideal decisions,
together with §2, shows that the finite parallel computation and
the finite sequential one disagree with probability at most
$\delta=\operatorname{poly}(n+H,L)(e^{-L}+2^{-b})$. Each of them
retains the input tape, writes its word, and reverses all temporary
work. Their joint vectors on uniform tapes therefore differ in norm
by at most $\sqrt{2\delta}$.

In the finite sequential computation, given the whole word, the
allowed tape values are a Cartesian product of intervals. Each
block of $b$ bits encodes an integer either below the threshold
or at least as large as it, according to the corresponding output bit.
Prepare that uniform interval in each block, controlled by the word.
Indeed the word fixes every prefix and every descent node. The
thresholds are recovered by the same batched sums in §3, now with
immutable true prefixes, so this conditional preparation has the
same asymptotic cost. An interval uses a uniform rank prepared by
binary conditional rotations followed by reversible translation.
Applying the inverse conditional circuit erases the finite
sequential tape exactly with ideal rotations. The remaining vector
has positive amplitudes for the rounded sequential law. Its distance
from the desired vector is at most $\sqrt{2\delta}$ since the total
variation distance of the two word laws is at most $\delta$ and
$(\sqrt a-\sqrt b)^2\le|a-b|$. The inverse applied to the actual
parallel state preserves its comparison error by unitarity.

Pad every batch and every array to the public schedule, handling
unused slots and $k=0$ by masks. Even a full $H$-record compaction
per batch fits the bound. The fixed layout of the word recovers all
active slot and tape locations from $k$. Unused bits are independent
and have the same Hadamards in both directions. Sorting networks,
fixed-precision arithmetic and every classical branch above admit
bounded-arity reversible implementations by retaining and reversing
intermediate records. The controlled rotations for uniform intervals
can be synthesized to an inverse-polynomial share of $\epsilon$ per
gate with a polylogarithmic cost. For small binary conditional
probabilities use squared absolute probability tolerances before the
square root. Increase $L,b$ so the two $\sqrt{2\delta}$ errors fit
the remaining budget. Since $D$ stays an explicit control, the bound
also holds on superpositions of these inputs and their references.

This is an analytic circuit estimate. The [small checks](../../../tests/test_skew_short_chains.py)
exercise the identities and coupling bounds, without compiling the
complete preparation circuit.
