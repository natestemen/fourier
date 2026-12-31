# How much of a balanced carrier fits through short path segments?

Take the [balanced staircase](joint-seed.md#7-slow-mass-loss-on-the-required-multiplicities)
with $k$ divisible by four, $q=kt$, $\theta=((q-t)^t,\ldots,t^t)$,
$\Lambda=(q^t,(q-t)^t,\ldots,t^t)$ and $\beta=((2t)^{q/2})$.
Here $q$ plays the role of $K$. Consider the limit $k\to\infty$.
The $2t$ vertical steps all have degree $q/2$. The total degree is
$m=qt$, and the break-even budget is $q^2t$.

**Result.** The required column-reading space alone has dimension
$\exp(\Theta(m))$. Splitting each vertical path adaptively into
segments, then applying the [joint seed](joint-seed.md) bound to
each segment separately, cannot certify even a small-o improvement on
the one-piece boxed allowance
$$
             q^{11/4}t^{1/4}=q^2t\,k^{3/4}.
$$
This remains true if each segment uses its better endpoint and
the cheaper of the two estimates in the joint seed analysis. The
obstruction is a rank bound on the proposed decomposition. It gives
no gate lower bound for a fused implementation. In particular it
does not apply to a change of basis retaining a large independent
quantum register while the smaller path calculation runs.
The [same obstruction](#5-adaptive-nearby-references) survives replacing
either endpoint of every segment by a simpler nearby diagram.
It even holds [simultaneously throughout an initial fraction of the descent](#6-the-first-quarter-of-the-descent),
when all surviving horizontal data and all emitted hits remain available.

There is also a [conditional saving](#4-a-conditional-saving-for-balanced-margins)
on a narrower class of paths with these same balanced lengths.

## 1. Rank of the required multiplicity space

The skew Schur function is $s_{(t^t)}^k$ by disjointness of the
squares. Transpose all diagrams, so the target becomes
$((q/2)^{2t})$. Write $W$ for the square representation of $U(2t)$,
of dimension
$$
 D=\prod_{1\le i\le t<j\le 2t}\frac{t+j-i}{j-i}.
$$
Since $W^*\otimes\det^t\simeq W$, decompose $W^{\otimes k/2}$
with multiplicities $a_\rho$. Pairing with its twisted dual gives
the following exact dimension $C$ of the column-reading lines,
one vector per copy, in the [determinant target](determinant-seed.md).
$$
 C=c^\Lambda_{\theta,\beta}=\sum_\rho a_\rho^2,\qquad
 \boxed{\quad
 \frac{D^k}{\binom{kt^2/2+4t^2-1}{4t^2-1}}
 \ \le C \le D^k .
 \quad}                                                       \tag{1}
$$
For the lower bound apply Cauchy–Schwarz to
$D^{k/2}=\sum_\rho a_\rho \dim V_\rho$. The sum of squared dimensions
over *all* types of degree $kt^2/2$ and length at most $2t$ is the
displayed binomial coefficient. Indeed the symmetric power of that
degree on $\mathbb C^{2t}\otimes\mathbb C^{2t}$ splits into the
corresponding pairs of equal types. This follows directly by taking
simultaneous permutation invariants in the two Schur–Weyl decompositions.

The distances $d=j-i$ have mean $t$. By convexity of
$\log(1+t/d)$, Jensen's inequality gives $D\ge 2^{t^2}$.
Each distance $d$ occurs
at most $d$ times, so summing $\log(1+t/d)\le t/d$ gives
$\log D\le 2t^2$. The denominator in (1) costs only
$O(t^2\log(2k))$ in its logarithm. Thus the rank is exponential
in the **entire** active area. Fixing the carrier index does not
remove this entropy.

## 2. Counting paths that admit cheap segments

Allow any division into positive durations $s_i$ summing to $2t$.
For a shape $\rho$ let $g(\rho)$ count distinct positive lengths.
For segment $i$ from $S_i$ to $T_i$ define
$$
 c_i=1+\min(g(S_i),g(T_i)),\qquad
                         B=\sum_i c_i s_i^2 .
$$
Even allowing a separate partition of time for every path, the
number of paths admitting $B\le B_0$ is at most
$$
            (4q+4)^{O(t)}\binom{6qt+3B_0}{3B_0}.              \tag{2}
$$
Here $B_0$ is integral. In particular $B_0=o(m)$ admits
$\exp(o(m))$ paths.

To verify (2), specify the segmentation, orientations and $c_i$'s
in $O(t\log(2q))$ bits. For each segment supply the simpler endpoint
separately. Positive lengths and their cumulative row counts are
two subsets of $[q]$, each of size $c_i-1$. This contributes at
most $\binom{2q}{2(c_i-1)}$ choices.
On a plateau of height $h$ of this endpoint, including a possible
zero plateau, changes $j$ steps away are a monotone list of $h$
integers in $[0,j]$. Both directions work since a vertical step
changes any row by at most one. This gives $\binom{h+j}j$
choices. Multiplying over plateaus and bounding by a single
binomial coefficient gives at most $\binom{q+c_i s_i}{c_i s_i}$
at any one of the $s_i$ times. Ignore the consistency constraints
to obtain an upper bound. For all these choices use
$\prod_a\binom{u_a+v_a}{v_a}\le
\binom{\sum_a(u_a+v_a)}{\sum_a v_a}$, by placing subsets in disjoint
intervals. The sums of $u_a$ and $v_a$ are at most $6qt$ and $3B_0$.
This proves (2) including the cost of all the intermediate shapes.

## 3. Comparison to the two separate schedules

For area $m_i=qs_i/2$ the leading terms charged by the two joint
estimates, up to constants and suppressed logarithms, are
$$
       P_i=\sqrt q\,c_i (q s_i)^{5/4},\qquad
       Q_i=(q s_i c_i)^{3/2}.
$$
Ignore all other terms, even the cost of the Bell states. Allow the
cheaper term independently at each segment. If the sum is $T$, then
$$
             B\le
 \frac{(2t)^{3/4}}{q^{7/4}}T+\frac{2t}{q}T^{2/3}.             \tag{3}
$$
On segments charged by $P_i$ use $s_i\le2t$. On those charged by
$Q_i$ write $c_i s_i^2=s_i Q_i^{2/3}/q$ and use $Q_i\le T$.
At $T=o(q^{11/4}t^{1/4})$ the first term of (3) is $o(qt)$
and the second is $o(qt\, k^{-1/6})$. Therefore only $\exp(o(m))$
basis paths qualify, even in the whole space of paths of the
prescribed lengths. This includes cases where the end of each
segment is selected using the full path.

In comparison, (1) requires $\exp(\Omega(m))$ independent inputs.
The same conclusion holds for the span of $\exp(o(m))$ linear
images of the qualifying space and with $o(m)$ ancillary qubits
carrying additional information. For an approximate isometry
factoring through this smaller dimension, a nonzero kernel forces
operator error at least one. The rank comparison concerns an
interface requiring the whole multiplicity to pass through these
spaces. A circuit with other intermediate representations or
a cheaper rule for the cost of multiple segments could evade it.

## 4. A conditional saving for balanced margins

Suppose $k\asymp q^\gamma$, $0<\gamma<\delta/22$, using the
[common Bell and reset saving](joint-seed.md). Use $L=k^3$
segments of length $O(t/L)$ with public cuts. Require $O(k)$
plateaus at each cut and allow arbitrary paths between cuts.
For the one-path preparation with the stated balanced lengths
the proposed bound is
$$
                  \widetilde O(q^3/k^{3/2}) .
$$
Indeed the total of the $Q_i$ charges is
$O(L(kqt/L)^{3/2})=O(q^3/k^{3/2})$. The remaining near-anchor
open term is $O(L k^2 qt/L)=O(q^2k)$. Use the
[localized H references](joint-seed.md#4-from-two-paths-to-one)
with intervals of $\lceil q/k^5\rceil$ rows, at most $O(k^5)$
intervals, and padded side $O(qk^5)$. The joint Bell and reset
term is $\widetilde O(k^4(qk^5)^{3-\delta})$. Preparing all
references independently of the unknown paths costs at most
$$
 \widetilde O\left(k^8(q^{3-\delta}+q(q/k^5)^2+(qk^5)^2)\right).
$$
All fit the stated bound. Save the shapes at the cuts, compose
the [whole-irrep versions](rounded-seed.md#3-removing-both-ends-without-a-probability-loss)
in reverse time order, and erase each saved shape against the
column type of its physical prefix by a nondestructive reset.
These $O(L)$ further resets fit as well. Use inverse-polynomial
error shares on the ideal inputs, including the adjoints.

For example suppose $L$ divides $t$ and set $r=t/L$. Pair the $k$
plateaus of height $t$, including the zero plateau. During each
segment of $2r$ steps grow one member of each pair by arbitrary
vertical strips to a rectangle $(r^t)$ of new cells. Grow the
other by the reflected complements of the selections, so at time
$j$ the cumulative row increments there are $j-x_{t+1-i}$ for
first-member increments $x_i$. Both sets are monotone, the step
sizes sum to $t$ per pair, and the gap $t$ between plateaus
suffices since all increments are between zero and $r$. At the
cuts every row has gained the same number of boxes. The count
per pair per segment is the dimension of $(t^r)$ in rank $2r$,
at least $(1+t/(2r))^{r^2}$ by the Weyl formula. Hence even
this example has $\exp(\Omega(kt^2\log L/L))$ distinct inputs.
The promise is on path support, without any claim that the
column-reading lines are concentrated there. Sections 1–3
explain the importance of that qualification.

## 5. Adaptive nearby references

Allow the [mixed closure](mixed-closure.md) choice of a reference
$Y_i$ of width $O(q)$, with $g_i$ plateaus including any zero
tail. Use either endpoint, and let $M_i$ bound both its distance
to $Y_i$ and the charge of the segment. Every strip has height
$q/2$, so the charge is $qs_i/2$ with **any** particle and hole
pattern. We can take integer caps $M_i=O(q^2)$, since neither
quantity exceeds a constant times $q^2$. Write $h_i=\sqrt{g_i M_i}$.
The two leading terms with these references are
$$
            P_i'=\sqrt q\,h_i^2 M_i^{1/4},\qquad Q_i'=h_i^3 .
$$

For fixed $i$ every vertex of the original segment is within
$2M_i$ edits of $Y_i$. The vector of differences on each plateau
is monotone. Its positive part and its reversed negative part
give two partitions, taking absolute values for the negative part.
The sum of the sizes of the resulting $2g_i$ partitions is at
most $2M_i$. For any $z>0$ the number of possibilities is at most
$$
 e^{2M_i z}\prod_{j\ge1}(1-e^{-zj})^{-2g_i}.
$$
Its logarithm is at most $2M_i z+2g_i\sum_{r\ge1}1/(zr^2)$
by expanding the logarithms and using $e^{zr}-1\ge zr$.
Taking $z=\sqrt{g_i/M_i}$ gives $O(h_i)$. Specifying $Y_i$
itself by plateau lengths and boundaries also takes
$O(g_i\log(2q/g_i))=O(\sqrt{qg_i})=O(h_i)$ bits.
Thus with caps, counts, orientations and segment lengths chosen
first, the logarithm of the number of paths is
$O(t\log(2q)+\sum_i s_i h_i)$. This includes $s_i+1$ vertices
per segment. Summing over all those preliminary choices costs
only $O(t\log(2q))$ additional bits.

If the sum of the cheaper terms is $T$, the segments charged by
$Q_i'$ contribute at most $2t T^{1/3}$ to $\sum_i s_i h_i$.
On segments charged by $P_i'$ use $M_i\ge qs_i/2$ and
Cauchy–Schwarz to get
$$
 \sum_{P_i'\le Q_i'} s_i h_i
 \le
 \left(\sum_{P_i'\le Q_i'} h_i^2 s_i^{1/4}\right)^{1/2}
 \left(\sum_i s_i^{7/4}\right)^{1/2}
 \le 2^{1/8} q^{-3/8} T^{1/2}(2t)^{7/8}.
$$
At $T=o(q^{11/4}t^{1/4})$ both contributions are $o(qt)$.
Again the total rank available this way is $\exp(o(qt))$.
The argument uses the original $q$ rows and the original
time segmentation. A simultaneous transformation that changes
the row rank, active alphabet or carrier is a different problem.

## 6. The first quarter of the descent

Use the [shortest H reference](joint-seed.md#7-slow-mass-loss-on-the-required-multiplicities).
Call a remaining V path cheap if **some** segmentation and choices
in §5 give total charge at most $T=o(q^{11/4}t^{1/4})$. There is
a subspace of the required column-reading inputs of dimension
$$
                    C\,(1-e^{-\Omega(m)})
$$
with **zero** projection onto cheap V paths after every number
$0\le j\le k/4$ of ideal passes. Here $C$ is
the full multiplicity in (1). This supports coherent choices of
the stopping cut without assuming that intermediate peaks have
classical values.

To see this, write $q_j=(k-j)t$. After $j$ passes the anchor is
the staircase with $k-j-1$ positive plateaus. The peak fits a
$q_j$ square. Indeed it was turned in the preceding anchor's
tight frame, and the initial peak fits at equality. Each of
the $2t$ V lengths lies in $[q/2-jt,q/2]$ by the capacity of the
preceding $t$ H runs at each pass and deterministic reversal.
Both particles and holes in rank $q_j$ therefore cost at least
$q/4$ per step. The argument of §5 with this constant still
gives $\exp(o(m))$ cheap V paths, uniformly over these passes.

All prior hit tables together use at most $2jt^2$ bits. Their
total population $z$ leaves mass $m-z$. Encode the surviving
H path by one incidence bit for each of the $q_j$ columns at
each of the $t$ H steps. The anchor is known, and a horizontal
strip uses any given column at most once. In the concatenation
of the H bits with the emitted hit tables, the number of ones
is exactly $m$, on $q_jt+2jt^2=m+jt^2$ sites. The joint number
of strings is bounded by
$$
                    \binom{m+jt^2}{m}\le \binom{5m/4}{m}.
$$
With $H(x)=-x\log x-(1-x)\log(1-x)$, all
non-V outputs of these passes together have log dimension at most
$$
                 (5m/4) H(1/5)<0.626m< m\log 2.
$$
For the last binomial coefficient give each bit independent
probability $1/5$ of zero and sum over the indicated strings.
The usual descent retains no extra intermediate labels.

For each cut compose its ideal partial isometry on the $C$ inputs
with the projection onto cheap V paths tensored with all other
outputs. Stack these maps for all the cuts into a direct sum.
Its rank is at most $\exp(0.626m+o(m))$, while (1) gives
$C\ge\exp(m\log 2-o(m))$. The common kernel proves the claim.
This argument counts dimensions and does not implement the
projections. If a partial descent has vector error $\epsilon$,
the norm in that cheap subspace is at most $\epsilon$ on the
common kernel, for each cut individually.

Thus a shortcut terminating the ideal descent early and independently
preparing its V segments by the two preceding estimates cannot
obtain the desired worst-case cost this way. Coherently changing
the interface, including by retaining extra information outside
the path pair and hit tables, or obtaining a better segment
estimate remains possible.

The [checks](../../../tests/test_balanced_rank.py) compare (1) with
direct ballot fillings, count small paths under adaptive splits and
verify the paired construction, signed partition encoding and entropy bounds.
They test identities and accounting,
without compiling the proposed quantum subroutines.
