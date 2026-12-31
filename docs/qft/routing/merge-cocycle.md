# Moving a whole permutation representation by local rotations

We use the [separated coordinates](merge-exit.md#4-what-survives-when-the-two-tails-grow-independently)
and the [reverse spin register](merge-spin-frame.md) on one axis.
Let $l$ be the number of low letters, $m$ the number of high
letters and $r=l+m$. The low data are the occupied slots of the
physical matching. High slots hold qubits. There is also a
symmetric spin register on $2h+l$ qubits. Use $M$ named records
including the $r$ letters and the spin register, padding to a
public $M\ge 8(h+r+l+1)$. Write
$$
       0\le s\le s_*=M/k,
       \qquad s_*\le c(2+\log(k+2))^{-C_0}
$$
for a sufficiently large fixed $C_0$. When varying $s$ all
counts and $M$ stay fixed and the formal large row parameter
is $M/s$. One can always take $C_0$ large in the
[reduction to the two long rows](merge-exit.md#10-one-circuit-across-the-ranges).
The construction uses the [shared partition simulation](../reductions/shared-partition.md).

**Result.** Let $R_s$ be the true active symmetric group action
in these coordinates, with $R_0$ the ordinary permutation
action. There is a real skew generator $A_s$ with evolution
$U'=A_sU$, $U(0)=I$ such that
$$
                   U R_0(g) U^\dagger = R_s(g)
                         \quad (g\in S_r).                      \tag{1}
$$
This corrects **every exchange simultaneously**, including
its row-dependent angle, on both high and low indices. There is
a proposed $\widetilde O(k)$ circuit at error $k^{-p}$ for
any fixed $p>0$. In the outer polar construction it suffices
to use inverse-polynomial accuracy in this step. The
averaging and final polar can still use arbitrary precision.

The other constraint is the kernel of $H_s=\sum_i P_i(s)$
where $P_i$ symmetrizes $X$ with active letter $i$ as in the
[width test](merge-exit.md#8-a-larger-range-from-squared-errors-of-single-exchanges).
It commutes with $R_s$ but (1) need not transport that kernel.
We prove local expansions of **all three** $A_s,H_s,H'_s$,
for use in correcting the kernel. In particular
$H'_s-[A_s,H_s]$ commutes with $R_s$ by differentiating.
No large permutation needs to be coherently stored at a local
simulation step.

## 1. The exchange on two moving wires

We use physical records throughout the generator construction.
Let $n_i$ indicate a low record, and $S_{ij}$ exchange two
records, including their masks and data. The output frame of
an adjacent crossing has two names $i,j$ in left-to-right
order. Write $L$ and $J$ for the sets of active names strictly
to the left and right of these two positions in that frame.
The names need not be in numerical order.

For $u=i,j$ put
$$
 T^L_u=\sum_{v\in L} n_u n_v S_{uv},\qquad
 T^J_u=\sum_{v\in J}(1-n_u)(1-n_v)S_{uv}
                  +\sum_{v\ {\rm spin}}(1-n_u)S_{uv}.
$$
Only the qubit values are exchanged with a spin position in
the last sum. The low content is its occupied-prefix JM
value minus two. The high content is $k+h-2$ minus its
reverse JM value, with the spin positions first and the
other high positions taken in reverse. Thus on a mixed pair
the gap is $M/s+\Delta$ with
$$
           \Delta=h-\sum_{u=i,j}(T^L_u+T^J_u).
$$
The definitions are Hermitian on all records. The stars
preserve the indicators, and the sums are unchanged by
exchange of the two anchors. Hence $\Delta$ commutes with
$B_{ij}=(n_i-n_j)S_{ij}$, which is skew, squares to minus
the mixed indicator and vanishes on pairs of the same kind.
The elementary correction, on the output side of the
ordinary swap, is
$$
      \exp(G_e(s)),\qquad
      G_e(s)=\arcsin\left(\frac{s/M}{1+s\Delta/M}\right) B_{ij}.
                                                                    \tag{2}
$$
Indeed multiplying it on the right by $S_{ij}$ gives the
diagonal entries $\pm 1/(M/s+\Delta)$ and the positive
square-root off-diagonal in Young coordinates. For equal
kinds there is just $S_{ij}$. The $\Delta$ for one event
is independent of $s$, so $[G_e,G_e']=0$.

On the physical sector these matrices give a representation
for all real $s$ in the stated range. They do so at every
$s=M/K$ with integer $K$ large enough by the separated Young
action. They are analytic at zero, so the group relations
extend to the whole small interval. The Taylor constructions
below may use (2) on all padded registers, where only the
individual orthogonal gates and the norm bounds are needed.

## 2. Sort once in the proof

For any permutation $g$ define
$$
 C_g=R'_s(g)R_s(g)^\dagger,\qquad A_s=\mathbb E_g C_g .
$$
All averages over a group use the uniform law. The product
rule gives $C_{gu}=C_g+R_s(g)C_uR_s(g)^\dagger$. Averaging
over $u$ gives $R'_s(g)=[A_s,R_s(g)]$ and hence (1).
This is the group cocycle identity.

Here is a particular calculation of $C_g$ which can be
evaluated locally. Label each wire by its *final* position,
so the initial name order is $g(1),\ldots,g(r)$ with
$g$ mapping each old position to its destination.
Move final name $1$ to the front by adjacent swaps,
then final name $2$ to second place, and so on.
Every inversion crosses exactly once. Write $e=(i,j)$
with $i<j$ for an inversion in this initial list. Its
output-side order at the crossing is $i,j$. The following
three tests require only relative orders.

* The event exists precisely if $j$ preceded $i$ initially.
* Events are ordered by increasing $i$ and, at fixed $i$,
  by decreasing initial position of $j$.
* A third name $v$ lies on the left of this crossing if
  $v<i$, or if $v>i$ and $v$ preceded $j$ initially.
  The other third names lie on the right.

The last test follows since the already sorted names are
a prefix, and the unsorted names except $i$ retain their
relative order. Slide the pure swaps to the right of the
product, conjugating each correction only by subsequent
pure swaps. With the events in chronological order
$e_1,\ldots,e_q$ the result is
$$
  R_s(g)=W_g R_0(g),\qquad W_g=e^{G_{e_q}}\cdots e^{G_{e_1}},
  \qquad
  C_g=\sum_b \operatorname{Ad}_{e^{G_{e_q}}\cdots e^{G_{e_{b+1}}}}
                                 (G'_{e_b}).                    \tag{3}
$$
Here $\operatorname{Ad}_V(B)=VBV^\dagger$ and (2) uses
the prescribed left and right sets in final names.
The expression applies to repeated *choices* of an event
in a power series, although no pair actually crosses twice.
At $s=0$, a given pair is inverted with probability $1/2$,
so $A_0=\sum_{i<j}B_{ij}/(2M)$. Its first integrated term
is the [collective correction](merge-exit.md#9-cancel-the-first-order-error-on-every-pair-at-once).

For $H_s$, choose $g_i$ sending the first position to $i$
and preserving the order of the others. Then
$$
 H_s=\sum_{i=1}^r
       \operatorname{Ad}_{W_{g_i}}
       \big(R_0(g_i)P_1(s)R_0(g_i)^\dagger\big).                \tag{4}
$$
The inner relabeling is a deterministic shift of a prefix.
The comparisons of §2 are local for this list as well,
given the anchor $i$.

## 3. Local Taylor coefficients

A list of length $d$ at scale $a$ represents
$$
           M^{1-d}\sum_{i_1,\ldots,i_d\in[M]}
                         B(i_1,\ldots,i_d).
$$
The matrix for that list acts only on its named records
and admits a clean corner at scale $a$. A repeated name
acts on the same record. Lists at a common length can be
added by adding their scales. Each such representation
has norm at most $Ma$.

We use polynomials
$$
       A^{[D]}_s=\sum_{n=1}^D s^{n-1} A_n,\qquad
       H^{[D]}_s=\sum_{n=0}^D s^n H_n,                          \tag{5}
$$
with the following bounds for an absolute $C$.
Each $A_n,H_n$ is a list of length $n+1$ at scale
$\le(C(n+1))^{2n}$, with a polynomial-cost local circuit
in $n,\log M$ and the precision bits. $H_0$ is the sum
of the on-site high spin tests at $s=0$. The derivative
of the second polynomial has the extra scalar factor
$n$. A simpler majorant $(C(n+1))^{3n}$ may be used
throughout, including that derivative.

To prove this, first fix a pair of anchors. The degree $d$
part of $G_e$ for $d\ge1$ uses $1/M$ times an average
over $d-1$ additional names at scale $C^d$. In fact
$\Delta/M$ is a single average of constant scale, with
a dummy name for $h/M$. Expand (2) using the arcsine
power series. At an odd power $v$ of its argument, the
additional term of order $d-v$ from the reciprocal has
absolute coefficient $\binom{d-1}{v-1}$. Use $d-v$
copies of the average, $v-1$ dummies and the factor
$M^{1-v}$ as an attenuation inside the block. The sum
of absolute weights is at most exponential in $d$.
The derivative seed $G'_e$ uses the same list with
scalar $d$ and exponent $d-1$ in $s$. For (4) we use
the [local first-letter expansion](merge-spin-frame.md)
of $P_1(s)$, with one anchor and $d$ averaged names
at scale $C^d$ in degree $d$. The pure permutation
in (4) just renames these positions. The term at
$d=0$ is the one-site test.

Now expand the conjugations in (3) or (4) by
$\exp(\operatorname{ad}_{G_e})$, using
$\operatorname{ad}_G(B)=[G,B]$. For a fixed total order
$n$, list the seed degree $d_0$ and the subsequent
positive degrees $d_1,\ldots,d_t$ in order from inside
to outside, with sum $n$. In (3) take $d_0\ge1$ and
require all subsequent events strictly later than the
seed. After that, or from the beginning in (4), the
chosen events are weakly increasing. A run of $v$
identical events has factor $1/v!$. Summing each pair
over all ordered anchors and testing its existence and
order exactly implements this expansion.

The normalization follows by connecting each new bracket
to a previous record as in the
[short conjugation proof](merge-peel-wide.md#11-conjugation-and-connected-commutators).
At fixed $g$, terms with disjoint supports commute.
For the first pair of equal names between the new list
and the inner list, identify those two slots, summing
the remaining names freely. Check that the chosen pair
is lexicographically the first equality. Subsequent
coincidences are allowed. If the old length was $b$
and the new one $d_j+1$, the product normalization is
$M^{1-b}M^{-d_j}=M^{1-(b+d_j)}$ as needed. The two
multiplication orders contribute opposite signs. The
new length is $b+d_j$ at scale cost at most
$2b(d_j+1)$ times the old and new scales.
Comparisons of the names, including tests against
earlier events, are classical on each term. They do
not enlarge its data support. This works also when
all the events are controlled by the anchor of (4).

There are at most $2^{n+1}$ compositions of either kind.
The product of $d_j+1$ for $j\ge1$ is at most $2^n$,
each old length is at most $n+1$, and $t\le n$.
The claimed scales now follow, including the initial
derivative factor in (3). These estimates apply also
to a prefix of the expansion stopped at any event.

**A local implementation.** A composition is specified
by cuts in an array of $n$ units, with a separate option
for zero seed degree. At a bracket use one uniform choice
from $n+1$ possible inner slots, rejecting excess slots,
and a choice from $d_j+1$ new slots. Form the identified
lists and perform the overlap checks. Use one bit per
bracket for multiplying on the left or right, computing
the sign and the list order reversibly. The local powers
in the seed and (2) use coefficient tables of polynomial
length, including the binomials above. All scale padding
and factorial weights may be included by rejection at
the stated common scale. The synthesis costs polynomial
time in $n,\log M$ and precision, without enumeration
of compositions or products.

For the group average in (3), only the relative initial
order of all the **distinct active names in this list**
is needed. A uniform permutation of them has exactly
the marginal law under a uniform $g$. Generate that
small order once for the whole term, including every
event and every occurrence of a prefix or suffix star.
Use the comparisons in §2 for all of them. An independent
order at each bracket would not evaluate the group average.
The comparisons for (4) use the known position $i$.
Repeated event factorials are evaluated after ordering
checks. Thus the complete local selection, its inverse
and block product use only the named records and local
work.

## 4. Stop at the first excessive order

The scale bounds of §3 grow too fast to justify summing
them to infinity at fixed $s$. We give the finite
remainder argument explicitly. After enlarging $C$,
uniformly for $0\le s\le s_*$ small enough,
$$
 \begin{split}
 &\|A_s-A^{[D]}_s\|
   +\|H_s-H^{[D]}_s\|
   +\|H'_s-(H^{[D]}_s)'\| \\
 &\hspace{24mm}\le
         M^2 (C(D+1))^{3(D+1)}s^D .                           \tag{6}
 \end{split}
$$
All norms here may be bounded on the full record extension
from the chosen products. Propagation *outside* the first
discarded event costs no norm multiplier.

Write $\Psi_e=\operatorname{Ad}_{e^{G_e}}$ and
$\Psi_{e,d}=[s^d]\Psi_e$. For $d\ge1$ and a list $B$
of length $b$ and scale $a$,
$$
             \sum_e\|\Psi_{e,d}(B)\|
                            \le Ma b C^d .                     \tag{7}
$$
Indeed its innermost bracket has degree $j\ge1$.
Summing the norm over event anchors and inner list entries
costs at most $Ma\,2b(j+1)C^j$ by the same first-overlap
count. In the other brackets at *this same event* we
keep the anchors fixed and simply use the coefficient
norm $C^v/M$ at degree $v$. Summing the compositions
gives (7). It remains true if $B$ depends on the event
through classical restrictions on all its terms, each
acting on the original list only, with uniform local
scale bounds. The bound counts norms of individual
terms before taking the sums. It also works when the
list contains the anchor $i$ of (4) and the event
comparisons depend on it. One freezes that anchor when
applying the norm bound. This reasoning is pointwise
in the initial order for (3).

Truncate the seed and expand chronologically through each
event, retaining only total order at most $D$, counting
the derivative seed of order $d_0-1$ as degree $d_0$.
The seed remainder alone summed in norm costs at most
$M(C')^{D+1}s^D$ in (3) and $M(C')^{D+1}s^{D+1}$
in (4) by its convergent series on the small interval.
At an event with incoming retained degree
$n\le D$, the new discarded part uses just the
single-event terms $d>D-n$ of (7). Their absolute tail
is bounded geometrically, since $Cs<1/2$. The retained
prefix has length $n+1$ and the §3 scale bound, with
all earlier event restrictions included. With the
factor $s^{n-1}$ in (3) or $s^n$ in (4), summation
over $n\le D$ costs at most
$$
              M(C'(D+1))^{2(D+1)}
                 \begin{cases}
                     s^D &\text{in (3)},\\
                     s^{D+1} &\text{in (4)} .
                 \end{cases}
$$
These are bounds summed over the possible *first*
discarding events. The discarded parts are then propagated
by the **exact** remaining $\Psi$'s. Equivalently at
each event the error is the previous error conjugated
by the exact gate plus the newly discarded polynomial
tail. In (3) each seed enters immediately after its
own crossing. This telescoping proves the first two
estimates in (6).

For the derivative of (4), differentiating the discarded
part costs one power of $s$ and at most an additional
$C'(D+1)$ by the geometric tail bound with degree
weight. Differentiating an exact outer suffix costs at
most $2\sum_e\|G'_e\|\le C'M$ in superoperator norm
by the product rule, since there are at most $M^2$
events and each fixed pair has derivative $O(1/M)$.
The estimates also hold at zero by continuity.
This proves (6) without a convergence assumption on
the high-order majorants.

## 5. Size of the circuit

Take $D=\lceil C_p(2+\log(k+2))\rceil$ for sufficiently
large $C_p$, and $C_0>4$, increasing it for any further
compositions with (5). One may assume $M\le k$ and
use direct polynomial algorithms below fixed thresholds.
Then (6) is at most $k^{-p}$ for any prescribed fixed
$p$, and the sums of the retained scales, **including
their powers of $s$**, are bounded by a polynomial in
$\log k$. The time weights can use their maximum at $s_*$
and scalar attenuation by powers of $s/s_*$. A basis-
controlled end time can similarly be included after
rescaling the interval to $[0,1]$. The polynomials and
the scale and comparison tables need only polynomially
many bits in $\log k$ and the desired simulation precision.
Their derivative bounds are at most $2^{\operatorname{poly}(\log k)}$.
Take skew or Hermitian parts of the local blocks according
to the exact global symmetry required.

For a list of length $d$, condition on its number $b$
of distinct names. The support is a uniform $b$-subset
and the list is an onto word on that support. The
[local completion table](merge-reservoir.md#2-a-sampling-rule-for-smooth-expressions-in-averages)
prepares this conditional distribution in polynomial
time in $d,\log M$ and the precision. The conversion
$M/\binom Mb=b/\binom{M-1}{b-1}$ costs at most $d$ in
local scale. The [shared partition theorem](../reductions/shared-partition.md)
therefore applies to (5) and to any skew combination
satisfying the same budget. Duhamel comparison using
(6) proves the cost claimed for (1). The same local
lists can also be used as inputs to further connected
commutator constructions. At this stage the moving
representation is corrected, and the remaining
condition is to [transport the kernel of (4)](merge-dressing.md).

For that use set $P=D+1$, $T=O(\log(k+2))$ and
$C_0\ge 8$. The scale of the positive degrees of
$H^{[D]}_s$ is bounded by the sum for $1\le n\le D$
of $((C(D+1))^3s_*)^n$. Thus its product with $2P^2T$
tends to zero, as required by the kernel transport.

The [dense reference](../../../experiments/merge_cocycle.py)
and [tests](../../../tests/test_merge_cocycle.py) compare the
moving stars with direct adjacent Young operators and the
full group average with an independent coset recurrence
through five active letters. They test the first-order
term, the nested series through order twelve and commutation
of the covariant derivative with the exchanges. In these
finite checks the parameter is $1/k$, with $M$ absorbed
in the coefficients. The shared partition cost argument
is analytical.
