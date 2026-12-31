# How much can a different reference remove across many passes?

In [§7 of the joint recursion](joint-seed.md#7-slow-mass-loss-on-the-required-multiplicities),
write $q=kt$, $k$ divisible by four, and take
$$
  \Lambda=((kt)^t,((k-1)t)^t,\ldots,t^t),\quad
  \theta=(((k-1)t)^t,\ldots,t^t),\quad
  \beta=((2t)^{q/2}).
$$
The skew diagram consists of $k$ disjoint $t$-squares. Set
$N=|\Lambda|$ and $m=|\Lambda|-|\theta|=kt^2$. Keep the V index
on the column-reading line of $\beta$ in arbitrary copies.

**Multi-pass result (§5).** For every fixed H reference independent
of the unknown V input, there are V inputs on the required carrier
lines for which $\Omega(m/\log k)$ letters survive
$\Omega(\sqrt k)$ passes with probability $1-\exp(-\Omega(m))$.
This holds even for H references with arbitrarily many runs. In
fact the assertion holds on a subspace of relative dimension
$1-\exp(-\Omega(m))$ that can depend on the reference. The argument
is uniform in $t$. Thus even charging just $s^{3/2}$ for every
pass of remaining mass $s$ already fails to certify any fixed
power improvement on the $\sqrt k\,m^{3/2}$ scale. **This is a
limitation of that accounting, not a circuit lower bound.**

**First moment (§§1–3).** Here the H path can additionally be
entangled with the unknown V multiplicity.

On the first open inversion the number $Z$ of emitted hits obeys
$$
              \mathbb E Z=O(m k^{-1/3}\log^{2/3}(2k)).              \tag{1}
$$
For example the probability of emitting even $m/2$ hits tends to
zero. This estimate also holds if the V carrier index is arbitrary
in the same isotypic component, expressed in singleton slots.
It does not require the physical Bell or reset estimates. It does
require the stated fixed peak. Later peaks can interfere, so one
cannot iterate (1) by conditioning on their values. A separate
multi-pass bound below uses H carrier shapes and applies without
conditioning on intermediate peaks.

## 1. A formula for the entire first moment operator

Work first in singleton Fourier coordinates, in the two copies of
$[\Lambda]$. For a removable box $c$ of $\Lambda$ put
$p_c=d_{\Lambda-c}/d_\Lambda$, where $d$ is the Specht dimension.
Write $P_{i,c}$ for projection to type $\Lambda-c$ on restricting
to the subgroup fixing letter $i$. Put
$$
             A_c=\sum_{i=N-m+1}^N P_{i,c}.
$$
These operators commute with permutations within the two blocks
of $N-m$ and $m$ slots. They are positive, $\sum_c A_c=mI$, and
$A_c\le Np_c I$ since the sum over all $N$ slots is invariant
and its trace is $Nd_{\Lambda-c}$.

Compressing the observable that counts matches of the last $m$
positions to the last $m$ images to the fixed Fourier shape gives
the exact operator
$$
             \mathcal Z_\Lambda=\sum_c
                    \frac{A_c\otimes A_c}{N p_c}.            \tag{2}
$$
Indeed for the event $g(N)=N$, restrict both matrix indices to the
last-letter branching basis. The sum of products of real matrix
entries over $S_{N-1}$ vanishes between different types and gives
$(N-1)!/d_{\Lambda-c}$ times two Kronecker deltas on type
$\Lambda-c$. The Fourier normalization contributes $d_\Lambda/N!$.
Independent translations on the two sides give the event $g(i)=j$,
then sum over the two tail sets. The deltas prove the operator
identity including off-diagonal matrix elements.

For an open inversion use any fixed prefix chains to $\theta$ on
both sides and complete the grid. The southeast block is inverted
first and its hits stay untouched by the remaining unitary, so
their count has precisely this expectation. Expanding signed strips
to singletons preserves the count. Each matching orbit has constant
count on its entire support, and the [signed grid](../hexagon/grid.tex)
intertwines its expansion with the signed vectors in the two indices.
Superposed run margins of one fixed grid are orthogonal sectors for
the completed table and its count observable. Equivalently work
throughout with arbitrary H vectors in the singleton space. Extra
reference systems are spectators in (2).

Number the removable corners from the top by $a=1,\ldots,k$ and
let $d=k+1-a$ be the index from the bottom. Define
$$
   C(n)=\prod_{s=1}^{n-1}\frac{2s+1}{2s}=\Theta(\sqrt n).
$$
The [hook ratio](../hexagon/grid.tex) is
$$
                      Np_a=t^2 C(a) C(d).                    \tag{3}
$$
For example one can take the product of the distances to addable
contents divided by the distances to other removable contents.
The two nearest addable corners contribute $t^2$. Successive
outward distances have ratios $(2s+1)/(2s)$ on each side.

## 2. Bound the V factor

The compression of $A_c$ to the carrier $\beta$ is identity on
its index times an operator on the copies. Evaluate it with that
index in column reading. Each column of $q/2$ letters acts by the
sign character internally, and permutations of whole columns
preserve the sign line. Indeed a rectangle filled by full vertical
strips has only one signed chain. These permutations act transitively
on its $m$ slots and do not affect the copies. Thus the expectation
of $A_c$ is $m$ times that of $P_{N,c}$.

Condition on the path before the last V strip, using the
[last-box formula](../induction/batched-induction.md). For either
sign $\sigma=\pm1$, strip length $h$ and set of contents $D$, the
probability of last content $x\in D$ is
$$
                  \frac1h\prod_{y\in D\setminus\{x\}}
                           (1+\sigma/(x-y)).                  \tag{4}
$$
All other contents have probability zero. The formula applies
to superposed earlier paths since distinct earlier paths are
orthogonal after the last-box projection. For $\sigma=-1$ a
vertical strip ending at $\Lambda$ takes a suffix of the rows of
each plateau. Within one plateau the factor for its bottom box
is the number of rows taken, at most $t$, by telescoping. Lower
plateaus contribute factors at most one. From the plateau $s$
places higher the factor is at most $(2s+1)/(2s)$ by taking
all its $t$ rows. Thus (4) at corner $a$ is at most
$t C(a)/(q/2)$. By (3), on the indicated V sector,
$$
              \frac{A_a}{N p_a}\ \le\ \frac{2}{C(d)} I.
$$
By positivity it suffices in (2) to bound just the H operator
$$
              \sum_{a=1}^k A_a/\sqrt{k+1-a}.                 \tag{5}
$$
This reduction keeps entangled inputs. As a quick weaker bound,
the bottom $r$ terms in (5) cost at most $O(t^2 r\sqrt k)$
by (3), the rest at most $m/\sqrt r$. Taking $r$ near $k^{1/3}$
already gives $O(m k^{-1/6})$.

### A matching order of magnitude for the shortest H reference

For the original $t$ horizontal steps of length $q$, every step
uses all columns of $\Lambda$. This is the unique signed H path
on that skew interval with those lengths. Permutations within
and between whole H runs act on its line by scalars and are
transitive on slots. Its $A_a$ expectation is therefore $m$
times the probability in (4) for the final horizontal strip.
All $k$ plateaus supply $t$ consecutive contents ending at
their respective removable corners. The product telescopes to
$$
    \frac{\langle A_a^{\rm H}\rangle}{N p_a}
      =\frac{mt}{q N p_a}C(d)
         \prod_{s=1}^{a-1}\frac{2s-1}{2s}
      =\frac1{2a-1}.
$$
Consequently on this reference
$$
    \frac{m}{2k-1}\ \le\ \mathbb E Z
      =\sum_{a=1}^k\frac{\langle A_a^{\rm V}\rangle}{2a-1}
      \ \le\ 2t^2 .
$$
The upper bound is just the physical table capacity. Thus this
first pass emits order $t^2$ hits in expectation, uniformly over
the V copies.

## 3. Use both strip orientations on the H side

Since (2) commutes with the H tail $S_m$, bound it separately on each H carrier
$\alpha$ and choose any one tableau index in that carrier. Take
the first $L$ rows in row order and the remaining cells in
column order. There are at most $L$ horizontal strips and
$m/L$ vertical strips. This index is trivial under permutations
within each of the indicated rows, and alternating within each
of the indicated columns, by the Young generators. This is a
choice of test vector for an operator norm bound. No basis-change
circuit is charged.

For a horizontal strip we use the original observable (2) with
its H sum restricted to slots of this strip. These restricted
terms add to (2) over the test tableau, each positive. Against
the V column reading, **one horizontal strip contributes at most
$2t$**. Indeed, in singleton matching coordinates, the alternating
symmetry of each V column and trivial symmetry of this horizontal
strip forbid two matches between that pair. A transposition of
the two slots in each group would fix the matching and negate the
coefficient. This is true regardless of the signs or lengths of
the other runs.

For each remaining vertical strip of size $h$, use the V bound
of §2 and (5) with its H sum restricted to this strip. Permute
its slots to the end. Slots in the strip have equal expectation,
so we can multiply (4) by $h$. Write $P(u)$ for the probability
that the last box lies in the bottom $u$ plateaus. We claim
$$
                P(u)\le \min(1,C_0\sqrt{ut/h})                \tag{6}
$$
for an absolute $C_0$. In a plateau with removable content $x_a$,
the strip has contents in $[x_a,x_a+t-1]$. For any subset of
$l$ distinct integral contents the unnormalized products in (4),
using just that subset, sum to $l$. This follows by partial
fractions of $\prod_y(1+\sigma/(z-y))$ at infinity. All the
products are nonnegative.

Include the bottom $2u$ plateaus in the
internal subset, truncating at $k$. For a corner in the bottom
$u$, the remaining plateaus are at distance at least $u+1$
in plateau indices. Their factors exceed one and are largest
when the closest available boxes are used. With at most $h$
such boxes, split them in groups of at most $t$. The factor
from the $j$th closest group is at most
$(2(u+j)+1)/(2(u+j))$ by filling the whole corresponding
plateau. The product is $O(\sqrt{1+h/(tu)})$ by the harmonic
sum. The sum of internal products is at most $2ut$ by the
same partial fractions. When $ut\le h$, this gives (6), and
otherwise the trivial bound suffices.

Split $d$ into dyadic intervals. By (6), each interval contributes
at most $O(\sqrt{th})$ to the strip's share of (5). Using
Cauchy–Schwarz for the vertical strips gives
$$
   \mathbb E Z\le 2tL+
      O\!\left(\log(2k)\sum_{\rm vertical}\sqrt{th}\right)
      =O\!\left(tL + m\sqrt{t/L}\log(2k)\right).
$$
Taking $L=\lceil t(k\log(2k))^{2/3}\rceil$ proves (1).
For H carriers with only $O(t)$ columns, using only vertical
strips gives $O(m k^{-1/2}\log(2k))$. More generally, if $O(t)$
strips of mixed signs suffice then this latter bound holds by the
same calculation.

## 4. A cumulative bound on every H carrier

Let $\alpha$ be any H tail carrier in singleton coordinates and
$Z_j$ the hits at pass $j$. Then, **on the full carrier sectors**
$\beta,\alpha$ including all indices and copies, the support obeys
$$
             \sum_{j=1}^r Z_j\le \sum_i\min(2rt,\alpha_i).      \tag{7}
$$
For example, if $\ell(\alpha)=O(t k^{1-\sigma})$ with fixed
$0<\sigma\le1$, some $c>0$ permits $c k^\sigma$ passes with
at least half the mass remaining on every branch. There is no
restriction on how many H runs encoded that carrier. More
generally, the retained mass is at least the area of $\alpha$
strictly to the right of column $2rt$. The statement extends to
superpositions by taking the weakest supported bound.

To prove this, temporarily use singleton letters. Track the
original labels of each emitted matching on both axes, retaining
the remaining labels in their current order. This tagging uses
only the output hit tables and deterministic order reversals.
At one inverse open step a tail permutation acts by relabeling
matched endpoints and the induced permutation on the ranks of
the unmatched slots, by the [cut identity](../hexagon/grid.tex).
Turning the skew path around a half turn and reversing its order
intertwines this last action with the slot-reversed one. Indeed
both differences of successive contents and the legal adjacent
swaps transport exactly. This works separately in every valley.
Induction thus gives the two tail group actions on the entire
output, with each $Z_j$ invariant. Consequently the pullback of
any test on the list of hit counts commutes with both original
tail groups. It suffices to check its vanishing on one pair of
carrier indices with arbitrary copies.

Take column reading for $\beta$ and row reading for $\alpha$.
These have the required signs on $2t$ V runs and lengths
$\alpha_i$ on H runs. The singleton and compressed hit laws agree
through all passes. Indeed, for a given table the signed shuffle
of the emitted endpoints depends only on the run lengths and
this table. With those endpoints fixed, the surviving slots
carry precisely the signed path vectors on their ordered ranks.
The reversal of a chain together with complementation transforms
each strip vector to the new strip vector, since reversing the
ordering of the contents and sending $x$ to a constant minus $x$
preserves its inversion count and all factors in the strip formula.
Induct for each table history. The shuffle data are spectator
vectors determined by that history, so interference within a
history is retained.

In the compressed description each H run can lose at most $2t$
hits per pass. The remaining lengths only reverse and shrink.
Summing over the original runs proves (7). This proof also works
for nonrectangular $\beta$, with $2t$ replaced by $\beta_1$.
For tall H carriers (7) can be vacuous even at $r=1$. The
first-moment estimate (1) still applies, and this argument leaves
open fast loss at later passes for those carriers.

## 5. A rank obstruction through order $\sqrt k$ passes for any fixed H

Write $W^{(r)}$ for the first $r$ inverse open passes with the
reversals of the [joint recursion](joint-seed.md#6-a-sufficient-fast-circuit-on-the-paths-alone).
In the following claim H is chosen independently of the input V
multiplicity, but can be any fixed state for the current parameters
and the known V carrier. The H state can be mixed, as when it has
an independent purification. Choose positive numerical constants
$c_1,c_2$ sufficiently small and set
$$
       r=\lfloor c_1\sqrt k\rfloor,\qquad
       s=\left\lfloor c_2 m/\log k\right\rfloor .
$$
For each such H there is a subspace of the required V multiplicity
space of relative dimension at least $1-e^{-\Omega(m)}$ on which
$$
       \Pr\left[m-\sum_{j=1}^r Z_j\le s\right]\le e^{-\Omega(m)}.       \tag{8}
$$
Since the remaining mass is nonincreasing this is a bound through
all these passes. No intermediate peak is measured or copied.

### Count a compressed output in each carrier sector

Work with tagged singleton slots as in §4. Pull back the projection
onto the event in (8). The result $E$ is a positive contraction
commuting with both original tail actions. Compress it to the
fixed peak $\Lambda$ and fixed initial carriers $\beta,\alpha$.
By Schur's lemma its carrier-index factors are identities. Denote
the remaining operator on both multiplicity spaces by $E_\alpha$.
To bound its rank, use column reading on V, and on H use the
Durfee choice of §3 with $L$ equal to the side of the largest
square in $\alpha$. This gives $p=2t$ V runs and $l\le2\sqrt m$
H-side runs. The latter can have either sign. They are test
vectors in the singleton transform, with no assumption that
same-sign cells have a fast circuit.

For one step, fix the table of *numbers* of emitted matches
between runs. The product of the internal permutation groups of
the runs acts transitively on matchings with those counts. The
stabilizer consists of permutations of the unmatched slots
within each run and simultaneous permutations on the matched
slots of each run pair. At a representative matching, projection
to the prescribed characters therefore requires signed strips
on the unmatched slots. A count above one between opposite
signs is impossible. Equal signs impose no such constraint.
All other coefficients of this orbit are determined by the
representative via the signed action. In particular there is
no independent space for the ordering of the emitted letters.
This is the same orbit argument as for
[signed compression](../hexagon/grid.tex), allowing repeated
partners in a run pair.

Turning and reversing the residual strips preserves their
characters by §4. The first table fixes their new lengths.
For clarity, even retaining *all* matching labels in the
singleton evolution cannot give extra rank here. Condition
on one representative first matching. On that branch the
remaining passes act on the signed residual with its new
lengths. Other first matchings of the same counts are related
by permutations within the old runs. On unmatched positions
these act within the corresponding residual runs, conjugated
by reversal. Thus their continuation is determined by the same
residual vector, with the labels transported. Equivalently,
at a cut for the whole $r$-pass output the data specify a
partial matching with a pass number on each edge. Its orbits
are precisely lists of counts for each run pair at each pass.
Its stabilizer acts on unmatched slots exactly as above, with
the deterministic order reversals. Either argument leaves one
pair of signed terminal paths for each feasible count history.

There are at most $rpl$ nonnegative integer counts with total
at most $m$. Thus the number of histories is at most
$\binom{m+U}{U}$ with $U=\lfloor4r t\sqrt m\rfloor$, since
the actual number of slots is integral. On the event in (8)
the two residual paths have total size at most $2s$. Their
anchor depends only on the original anchor and the pass count.
All residual shapes fit inside the previous frame and hence
inside the $q$ square. For each step it suffices to specify
the nonnegative row increments on $q$ padded rows. This uses
at most $V=\lceil4q\sqrt m\rceil$ count positions across
both paths. In particular we need no new diagram description
per history. Dropping consistency constraints gives
$$
         \operatorname{rank} E_\alpha\ \le\
    R:=\binom{m+U}{U}\binom{2s+V}{2s}.                       \tag{9}
$$
Indeed $E_\alpha$ is the Gram matrix of this projection of
$W^{(r)}$ on the two chosen carrier indices.

The [balanced multiplicity bound](balanced-rank.md#1-rank-of-the-required-multiplicity-space)
gives a V dimension $C\ge\exp(c_0 m)$ for some absolute $c_0>0$
and all sufficiently large $k$, uniformly for $t\ge1$. Here
$U/m\le 4c_1+1/m$ and $V/m\le4\sqrt k+1/m$. By
$\log\binom{a+b}{b}\le b\log(e(1+a/b))$ for $b>0$, the first
factor in (9) costs $O(c_1\log(1/c_1))m+o(m)$ in its logarithm.
The second costs at most $(c_2+o(1))m$. Choose $c_1,c_2$ so
$R/C\le e^{-c_3 m}$ for some $c_3>0$. Using occupancy counts
here avoids a factor of $\log t$ in either estimate.

For concrete constants one can take $k\ge2^{16}$, $c_1=1/128$,
$c_2=1/16$, $c_3=1/16$ with natural logarithms and $U$ rounded down.
Indeed $U/m\le1/32$ and $V/m\le5\sqrt k$. Using monotonicity in
both arguments of $b\log(e(1+a/b))$ gives
$$
  \frac{\log R}{m}\le\frac{\log(33e)}{32}
       +\frac{\log(e(1+40\sqrt k\log k))}{8\log k}<0.31.
$$
Here $1+40\sqrt k\log k\le k^{5/4}$ throughout the range.
Equation (1) of the balanced rank note gives
$\log C/m\ge\log(3/2)-(4/k)\log(e(1+k/8))>0.40$ there.
These constants are only a sufficient example.

### Return to the actual H state

Let $E_{\rm H}$ be the positive effect for this event on the
$C$ V copies when the specified H state is supplied. Its trace
is at most $R$. To see this for a pure H vector, expand it
by carrier $\alpha$ and index $i$ with multiplicity vectors
$h_{\alpha i}$. The identity on the H carrier index implies
$$
 \operatorname{tr} E_{\rm H}
   =\sum_{\alpha,i}\operatorname{tr}
     \big[E_\alpha(I_C\otimes |h_{\alpha i}\rangle
                      \langle h_{\alpha i}|)\big]
   \le R\sum_{\alpha,i}\|h_{\alpha i}\|^2=R.
$$
Mixing or purifying H keeps this inequality. There is no factor
counting H carriers or indices. As in §4, the same bound holds
in the signed implementation by singleton expansion, also for
superposed margins since the hit history and final residual
lengths determine the original margins. At most a fraction
$e^{-c_3m/2}$ of the eigenvalues of $E_{\rm H}$ exceed
$e^{-c_3m/2}$. The complementary spectral space proves (8).
This does not supply a single subspace working for all H at
once, or cover a reference correlated with the unknown V input.

### Consequence for costs

On those inputs even a schedule charging the *actual* mass
$s_j$ before each of the first $r$ passes at rate $s_j^{3/2}$
would have expected charge at least
$$
        \Omega\left(\sqrt k\,m^{3/2}/(\log k)^{3/2}\right).
$$
Here $\sqrt k\,m^{3/2}=q^2t$. This exceeds
$m^{3/2} k^{1/2-\tau}$ by a polynomial up to logarithms for
every fixed $\tau>0$. In the scaling of the determinant
reduction $k=\Theta(q^\gamma)$, $0<\gamma<1/2$, the layout
term $k q^2$ is smaller too. This concerns a proposed sum of
independent charges. Neither the price of one pass nor the
cost of a fused map follows from rank (9).

### How many passes would have to share one charge?

Consider any grouping of consecutive passes with at most $L$
passes per group. Suppose an estimate still charges the $3/2$
power of the mass at entry **once per group**, even if all
internal work and every output hit are free. Through the first
$r$ passes in (8), at least $\lceil r/L\rceil$ groups start.
Each starts at mass above $s$ on the high-probability event of
(8). This argument uses the joint law of the tagged outputs and
does not require observing intermediate states. To meet
$\widetilde O(m^{3/2}k^{1/2-\tau})$ for that estimate requires
$$
                         L=\widetilde\Omega(k^\tau).
$$
For the shortest reference, [the capacity proof](joint-seed.md#7-slow-mass-loss-on-the-required-multiplicities)
keeps at least $m/2$ through $k/4$ passes deterministically.
In that case the same accounting requires
$$
                         L=\widetilde\Omega(k^{1/2+\tau}).
$$
The second statement holds for every input in that sector.
For instance, at $\tau=1/8$ the shortest reference requires
sharing the charge over order $k^{5/8}$ passes up to logarithms.
No such requirement follows for a group priced below this rate
or a transformation that changes the intermediate representation.

## 6. Tight cuts cannot split the first pass

There is a further restriction on using
[tight cuts](partial-dual.md#1-the-bound-and-its-controls) with
the specified V column reading. Use any H reference with fixed
run lengths $h_j$. For a cut after $a$ V runs and $b$ H runs the
slack is
$$
 \delta(a,b)=ab+\sum_{i>b}\min(a,\theta_{i-b}-\theta_i)
       -a q/2+tq-\sum_{j\le b}h_j .
$$
In the first $b$ H runs each of the $q$ columns of the skew
diagram gains at most $\min(b,t)$ boxes. When $b\le t$ the sum
over $i$ is $(k-1)b\min(a,t)$, so
$$
 \delta(a,b)\ge
   \begin{cases}
     a q/2 & 0\le a\le t,\\
     b(a-t)+q(t-a/2)&t\le a\le 2t .
   \end{cases}
$$
For the first line the minimum over $0\le b\le t$ is at $t$.
When $b>t$, the upper envelope
$U_i(a,b)=\min(\theta_i+a,\theta_{i-b})$ with nonpositive
indices infinite increases weakly in $b$, while the bound $tq$
on the horizontal prefix stays fixed. The same lower bound as
at $b=t$ therefore applies. Thus every cut with $0<a<2t$ has
strictly positive slack, and there is no tight cut dividing the
V runs into two nonempty lists. This concerns that routing
criterion alone, without a cost lower bound on a fused circuit.

## Checks

The [tests](../../../tests/test_hit_expectation.py) compare the full
matrix in (2) on singleton skew sectors with signed open inversion,
check the staircase hook ratio, and check the strip estimates with
explicit contents. They verify two-pass covariance and the support
bound in a small nontrivial sector, enumerate signed matching
orbits with repeated partners, and check the tight-cut inequality.
These finite tests do not estimate the cost of a fused circuit.
