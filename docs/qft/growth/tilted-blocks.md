# Removing the factorial cost for small Young subgroups

15 December 2026. Consider consecutive blocks
$K=S_m\times\prod_i S_{b_i}$ of total size $n$, $b_i\le b$.
The first block may have any size. In the notation of
[the elementary construction](young-subgroup-extension.md),
a stronger candidate bound is
$$
 \boxed{\quad F_n\iota_K F_K^\dagger:\quad
                  n\,\operatorname{poly}(b,\log(2n/\epsilon)).\quad}       \tag{1}
$$
Thus the full two-index Young QFT on an arbitrary superposition of
raw permutations preserving the given blocks is quasilinear for
$b=\operatorname{polylog}(n)$ and $m=0$. For arbitrary $m$ one
can take the first factor already transformed, or charge one
additional $F_m$. There is no shape promise. The statement allows
high accuracy and superpositions of all representation labels
and copies encountered in the calculation.

The challenge in the elementary construction is an attempt with
success as small as $2^{-b}/b!$. Here the proposal deliberately
places extra probability on paths where new cells are close.
A single projected operation on a **whole batch** then has desired
amplitude $1/2$, up to a negligible clipping loss on the actual
trajectory. Neither rejection on many independent successful bits
nor estimation of an LR coefficient occurs inside the iteration.

## 1. The local likelihood ratio

For a block of size $r\le b$, input $(\alpha,P,Q)$ and current
$\mu$ of size $a$, use the [local skew matrix unit](skew-unit.md).
Set $d=d_\alpha$, $c=c_{\mu\alpha}^\nu$, $f=f^{\nu/\mu}$ for the new
endpoint $\nu$. Sort the new cells by content and cut at gaps
at least $R=8b^2$. Write $r_j$ for cluster sizes, $h=\prod_j r_j!$,
and $t$ for the product of the numbers of legal orders inside
each cluster. Then $f=r!t/h$. The local circuit consumes the block's
input labels with success component $\operatorname{vec}M/\sqrt{dt}$.
Its squared norm is $c/(dt)$, including zero when $c=0$.

Write $q_i$ for the ordinary one-box Plancherel probability of
the cell at step $i$ of an auxiliary legal order of the skew cells.
For any one order its ordinary probability is $\prod_i q_i=
a!d_\nu/((a+r)!d_\mu)$. By the [block law](young-subgroup-extension.md#1-the-block-law-and-its-full-multiplicity-vector),
the desired mass of this order, when the target endpoint uses a
uniform extra order, is exactly
$$
                    \left(\prod_i q_i\right)\frac{h c}{d t}.
                                                               \tag{2}
$$
The matrix-unit circuit supplies the last ratio except for $h$.
One cannot afford unconditional amplification by $\sqrt h$.

## 2. A proposal with one canonical code per order

Fix a batch of $B$ blocks, $u\le bB$ individual letters. For every
letter use a fresh branch bit of probability
$\theta=1/(16bB)$, implemented by a positive rotation. If unset,
make an ordinary addition with probabilities $q_i$ by the corrected
reflected walk of [the Fourier extension](fourier-extension.md).
If set, choose uniformly one of
$$
     M=b(2bR+1)
$$
codes consisting of a reference position in the **same block** and
an integer offset in $[-bR,bR]$. If it is an earlier position and
the resulting content is addable, take that cell. Otherwise add to
the first row as a deterministic fallback and record an invalid
code. This ensures that even the failed proposal follows legal
shapes. The success test below excludes all invalid codes.
The probability of each forced code is $p=\theta/M$.

After obtaining the whole order, call the first occurrence of
each cluster its anchor and all other occurrences followers. Require
ordinary branches exactly at anchors and forced branches exactly
at followers. Each follower must refer to its own anchor by the
actual offset. This is always possible since the cluster diameter
is at most $bR$. The specified anchor fixes a unique code even
when contents repeat. A path with $l$ followers in a block has
$h\le b^l$ by $r_j!\le b^{r_j-1}$. Its canonical proposal mass
is the product of $(1-\theta)q_i$ at anchors and $p$ at followers.

Apply a positive attenuation whose **squared** factor in each
block is
$$
        \frac h{b^l}\prod_{i\ {\rm follower}}
              \min\{1,\ b(1-\theta)q_i/p\}.                   \tag{3}
$$
Apply the skew matrix-unit operation and require its good flag.
Multiplying the probabilities shows that the resulting mass for
this order is exactly (2) times
$$
   (1-\theta)^r \prod_{i\ {\rm follower}}
               \min\{1,\ p/[b(1-\theta)q_i]\}.                \tag{4}
$$
This is a direct product of local arithmetic operations, with
polynomial bit lengths even for $h$ as large as $b!$. For the
whole batch add a final squared attenuation
$1/(4(1-\theta)^u)\le1$, since $(1-\theta)^u\ge15/16$.
The successful amplitude before clipping is now $1/2$ of the
desired amplitude. The skew block acts independently of the order
used to describe its endpoint, with the same positive normalization
and the same copy sum for all these orders.

On the canonical branches remove the forced codes by recomputation.
For ordinary draws erase the conditional walk tapes as in
[the path proof](plancherel-path.md#4-removing-the-extra-rejection-bits).
The branch bit can be erased against the anchor test since the
underlying order is still present. Give unused tapes their free
preparation and its inverse. The remaining auxiliary order in
each block is tested against the positive uniform legal order
given its cell set, by inverse preparation and a zero flag. This
uses [exact small skew counts](skew-unit.md#3-cost-on-small-records).
Thus the compressed good operator is exactly
$$
                 K_0=ZV/2,\qquad 0\le Z\le I,                 \tag{5}
$$
in the ideal sequential-proposal calculation. Here $V$ is the
desired isometric extension for the batch. The diagonal value of
$Z$ on an output endpoint chain is the average over its independent
uniform legal orders of the square root of the product of clipping
factors in (4). It depends only on that chain and the retained
batch-start shape. All other scratch, including the unordered cell
sets, is recoverable from the output pair or tested zero. Bad
branches have separate flags. In particular $Z$ is one on chains
where no order clips, and the loss in its mean is at most the
probability of clipping on an ideal target path with uniform orders.

## 3. The concentration and scheduling argument

Let $s$ count letters already added after the unrestricted first
factor. Use $L$ a sufficiently large multiple of
$\log(2(n+2)/\epsilon)$, and apply the arbitrary-start atom bound
of [Fourier extension, §2](fourier-extension.md#2-a-bound-independent-of-the-initial-shape)
with enlarged parameter
$$
       L'=C\left(L^2+b^4+1\right),\qquad H=O((L')^3).
$$
By increasing constants, except with probability
$\operatorname{poly}(n,L')e^{-L}$, the ordinary atom maximum is
at most $H/\sqrt{s+1}$ at every needed time, in **two** processes.

1. On the ideal block trajectory with the extra uniform orders,
   (2) of [the second-moment argument](young-subgroup-extension.md#2-many-prescribed-types-still-give-a-diffuse-growth-law)
   bounds the second moment of the density at any preceding
   boundary by $\exp(C_0 b^4)$. Continue by ordinary growth to
   the next boundary. For the one block containing the time under
   study, (2) above changes the path density by at most $b!$,
   since $h\le b!$ and $c/(dt)\le1$. Apply Cauchy–Schwarz at
   the preceding boundary and use the ordinary bound at the
   desired time. Earlier auxiliary orders are integrated out.
2. At any one batch start distributed as in the ideal algorithm,
   run its sequential **proposal**, including invalid-code fallbacks.
   The number of forced branches has mean at most $1/16$ and
   exceeds $C_1 L$ with probability at most $e^{-2L}$ for large
   $C_1$. Conditional on any particular branch pattern and codes
   within this cap, every forced choice increases the path
   likelihood ratio against ordinary growth by at most $n+1$.
   Indeed every addable probability is at least $1/(a+1)$ since
   the new dimension includes the old one. Thus the loss in the
   tail calculation is at most $(n+1)^{C_1 L}$ together with
   the same second-moment bound at batch start. This is covered
   by $L'$. Average over the codes and union bound over times
   and batches.

These arguments hold for every starting irrep and every sequence
of input labels. They use the actual distribution of the start
of each batch, without assuming an atom estimate for every possible
starting diagram in isolation. On a superposition, earlier output
indices remain available. Distinct local labels have orthogonal
matrix units even at a fixed endpoint, so the chain probabilities
for diagonal tests are mixtures with no interference.

At elapsed size $s_0$ take
$$
 B=\left\lfloor\frac{\sqrt{s_0+1}}{C_2 b^2 M H}\right\rfloor ,
                                                               \tag{6}
$$
shortening the last batch to its number of remaining blocks.
Start this scheme only when the unfloored quantity is at least
two. Then $b(1-\theta)q_i/p\le 16 b^2 B M H/\sqrt{s_0+1}\le1$
on the good ideal paths. Thus clipping in (4) has the small
probability just proved. There are at most
$O(b^2 M H\sqrt n)$ batches by dyadic summation, using that a
block advances the size by at least one.

The earlier segment up to the first such boundary has length
polynomial in $b,L$ from (6), including the crossing block.
It can be done by ordinary sequential induction even when the
first factor has large size $m$. Undo the small block transforms,
form their raw permutation on this appended segment, and convert
to insertion digits there. For a segment of length $v$, all its
digits in the full permutation are $m+i$ with $1\le i\le v$.
Hence in [the streamed induction](../../../experiments/streaming_induction.py)
the first $m$ letters are inactive. One can equivalently implement
the induction steps directly on the short suffix. Prepare the
one-step branching amplitudes by the addable-content formula,
act by each suffix transversal using at most $v$ adjacent Young
generators, and block-encode the desired induction by superposing
and erasing its **suffix** digit. More explicitly, keep the digit
while applying the identity-coset embedding and the controlled
transversal, then project that digit onto the uniform vector of
the allowed digit range. The different coset images are orthogonal,
so the success amplitude is the known inverse square root of this
range for all inputs. A polar transformation costs
$O(\sqrt v\log(2/\epsilon'))$ uses at each of the $v$ stages.
The embeddings each cost at most $\widetilde O(n)$ by the
[one-point construction](../reductions/mask-phase.md#6-unrestricted-point-tests-and-the-cost-of-composing-them).
This gives $n\,\operatorname{poly}(b,L)$ for the early segment,
also when it covers all the blocks.

## 4. Cost and accuracy of the parallel proposal

One slot now comprises an entire block. Use the common raw tapes
and clipped, sorted guessed row updates of [the path construction](fourier-extension.md#3-an-auxiliary-square-of-quadratic-area-with-short-records).
A slot computes its at most $b$ internal steps sequentially.
For the comparison take $e$ erroneous earlier blocks, so the
initial symmetric difference is at most $2be$. Until the first
different cell the difference stays the same. For ordinary steps,
the common reflected walks and shared correction bits disagree
with probability at most $C_3 be H/\sqrt{s_0+1}$ per letter on a
good true proposal prefix. Use the scheduled absolute size for the
correction. The true complement rates are at most twice the up
atoms by reflection. This uses the bound on the **proposal**
trajectory in part 2 above. For a forced branch simply charge all
its probability if $e>0$. If $e=0$ the two simulations are identical.
Taking a union bound over the block gives
$$
      e\left(C_3 b^2 H/\sqrt{s_0+1}+b\theta\right)
$$
plus the probability of a bad true prefix. This calculation is
conditional only on earlier slots and earlier steps of this slot.
The current tape is fresh under that conditioning. The forced
branch decision is reused exactly on successive sweeps. Summing
over all $B$ slots contracts expected errors by at least a factor
of two for sufficiently large $C_2$, since $Bb\theta=1/16$.
After $O(L)$ sweeps the chance of any wrong block is
$\operatorname{poly}(n,L')e^{-\Omega(L)}$, averaged at an ideal
batch start. This statement compares the whole proposal, before
any quantum skew tests.

Store the starting shape by $O(\sqrt n)$ runs and use
$O(bB)$ events. Each simultaneous row, column or valid-start
query costs $\widetilde O(\sqrt n+bB)$ by the compressed joins.
For a forced step, the possible addable row of a given content is
found by binary search in the strictly decreasing sequence
$\sigma_i+1-i$, followed by the local addability test. Include
the $O(b)$ internal updates of that slot. This also implements
the fallback. Walk and retry caps and the conditional tapes are
the ones in the path proof. All other local actions have polynomial
cost in $b,L$. There is one additional numerical query in (3).

### Evaluating all requested growth probabilities

On valid output orders, list the addable and removable contents
of the starting shape by the compressed runs. Its rational
growth function has one simple pole per addable content and one
zero per removable content. Each addition at $y$ multiplies it by
$(z-y)^2/((z-y-1)(z-y+1))$ by (4) of the extension proof.
Represent this as three signed log-distance events at $y,y-1,y+1$
of charges $2,-1,-1$. For a query at a legal addable $x$ the
residue magnitude is the exponential of the sum of signed
$\log|x-z|$ over the initial charges and the earlier events,
**omitting every term at $x$**. The net exponent there is $-1$
and the residue is positive. No cancellation of near poles is
performed numerically.

Decompose time prefixes into dyadic intervals. Each event occurs
once per depth, each query requests at most one interval per
depth. Within an interval use the [dyadic log-potential method](../compiler/exterior-resources.md#3-integer-moments-for-the-residue-masses)
on the line of contents, with signed moments and the interval
identifier in the sort key. As in [the compact polar calculation](../reductions/kronecker-spin.md#4-the-polar-operation-fits-the-gate-budget),
the separated box pairs have constant multiplicity per scale and
a convergent Taylor series of logarithmic length. Equal sites
are omitted exactly and unit distances contribute zero. This
gives all probabilities to inverse-polynomial absolute accuracy
in $\widetilde O(\sqrt n+bB)$ gates. The factors $p^{-1}$ in
(3) and the sum of terms in a logarithm are polynomial in $n,b$.
Use squared absolute tolerances for the final rotation amplitudes,
clip rounded probabilities to $[0,1]$, and use exact integer
tests for legality. Invalid paths may be rejected before these
queries. The per-batch cost, including the reverse calls, is
$\widetilde O((\sqrt n+bB)\operatorname{poly}(b))$.
Together with (6) and the early segment this gives (1).

## 5. One amplification round and why average bounds suffice

Use the projected unitary with good block $K$ (including the last
attenuation) and perform one oblivious amplitude amplification
round with its overall sign chosen so the good block is
$3K-4KK^\dagger K$. Use the compressed starting diagram as a
read-only control. The source predicate tests legal labels on the
active blocks and zero local work. The success predicate includes
the local output format, flags and all required clean ancillas.
Both reflections act as identity on all earlier tableau records,
later block labels and other inactive registers. Neither predicate
scans those spectators or reflects about any earlier prepared state.

Batch boundaries and physical slots are public. Convert the initial
prefix shape once. From each batch's active cell records and starting
runs compute a fresh compressed end diagram by splitting and coalescing
runs. A persistent copy of the old diagram can remain as a spectator.
After the entire calculation remove these records by reversing the
same updates, using the retained output segments, before the final
tableau conversion. Each update or local predicate uses only
$O(\sqrt n+bB)$ records with polynomial work in $b,L$ per record.
The final conversion and any scan of the full output occur once.

For the ideal sequential block (5), put $z=\|(I-Z)V\psi\|$ for
a unit input. Then
$$
 \|(3K_0-4K_0K_0^\dagger K_0)\psi-V\psi\|
 \le \tfrac32 z+\tfrac12(z+\|(I-Z^2)V\psi\|)\le 3z.
$$
The square of $z$ is bounded by the clipping probability, since
$0\le Z\le1$ and each missing amplitude is at most the conditional
probability of a clipped order. A compressed error $\eta$ against
an ideal unit vector gives total clean error at most $\sqrt{2\eta}$
by the real overlap, including every failure flag.

For precision about the parallel comparison, keep that same
compressed batch-start diagram as an unchanged control. Fix this diagram
$\mu$. The raw-tape state for the parallel proposal differs
from the sequential one by at most $\sqrt{2\delta_\mu}$ in norm
when their classical outputs disagree with probability
$\delta_\mu$ under the raw tape law. This bound is uniform in every other input at
fixed $\mu$. In particular the proposal precedes the skew circuit
and is independent of the input types. The same conditional
erasure, projections and skew operations can be applied to both.
Finite reflected walk comparisons incur the additional uniform
errors described in [the path proof](plancherel-path.md#4-removing-the-extra-rejection-bits).
The sequential comparison can use a common extension by unused
random lists, or compare the capped forward and restored good
records before taking the successful block. Thus the operator
difference from (5) in this controlled sector is bounded by
$O(\sqrt{\delta_\mu})$ plus the uniform precision errors. This
also controls its adjoint as a compressed operator. On contractions
the cubic above is Lipschitz in operator norm with constant at most
15 by telescoping. Since the label $\mu$ is preserved, the squared
comparison error on the ideal input averages over $\mu$.
The second concentration argument and contraction estimate bound
exactly this average. There is no use of a claim that a speculative
circuit is close on all atypical starting diagrams.

Take a hybrid over batches with the input to the changed batch
always ideal. Choose constants in $L,L'$ for the square roots
in the foregoing estimates and for all polynomial union bounds.
Arithmetic, local Fourier transforms, positive polar circuits,
rotations and controlled inverses take inverse-polynomial shares
of the requested error in the physical gate count. The logarithmic
cost of these precisions is already included. This gives a clean
isometry estimate on arbitrary superpositions, with no recursion
of the amplification across batches.

[Exact probability checks](../../../tests/test_tilted_growth.py) verify (2)–(4),
including clipped paths, and compare exact density moments to
both comparison bounds for several nonempty starting diagrams. The [local circuit tests](../../../tests/test_skew_unit.py)
and [subgroup tests](../../../tests/test_young_subgroup_extension.py) check
the two representation-theoretic steps independently. The proposed
circuit has not been synthesized end to end.

## 6. The remaining gap

The raw input promise fixes the block membership of each letter.
For equal block size $b$ with $b\mid n$, the domain has dimension
$(b!)^{n/b}$, whereas arbitrary inputs have dimension $n!$.
At $b=\operatorname{polylog} n$ their ratio is
$\exp(-n\log n+O(n\log\log n))$. A coherent superposition of unknown
cosets cannot be supplied as an extra classical control and then
discarded. The [fixed phase](../reductions/mask-phase.md) targets exactly
such a coherent permutation readout. Neither the skew matrix unit
nor the aggregate attenuation implements that phase on all labels.

### A lower bound for using the new subgroups only as reflection tests

The [prescribed-assignment barrier](../reductions/mask-phase.md#7-linear-calls-even-for-arbitrarily-long-simultaneous-equality-tests)
extends to the projections just constructed. Allow one query to
reflect about the Fourier image of **any translate on either side**
of any such $K$, with one unrestricted factor and all other factors
of size at most $b$. Allow coherent choices and arbitrary free
processing within each Young shape. Then any implementation of the
alternating-mask phase to fixed clean error below one uses at least
$$
                       \Omega_\epsilon(n/(1+b^4))
$$
queries. In particular polylogarithmically many such block tests
cannot suffice when $b$ is polylogarithmic. This is a restriction
on using the image reflections, and does not charge unrestricted
uses of the isometries themselves as these queries.

Indeed use the observable $A(\sigma)=(\sigma_1-\lceil3n/4\rceil)_+$
of the prescribed-assignment argument. Under ordinary growth from
any fixed starting shape an increase at any one step has conditional
probability at most $2/n$. For the total increase $X$ this gives
$\mathbb E e^{2X}\le(1+2(e^2-1)/n)^n=O(1)$, by conditioning on
successive steps. Under the block law the second-moment inequality
(2) of [the elementary argument](young-subgroup-extension.md#2-many-prescribed-types-still-give-a-diffuse-growth-law)
and Cauchy–Schwarz now give $\Pr(X>t)\le C\exp(C'b^4-t)$.
Sum the minimum of this bound and one to get
$\mathbb E X^2=O((1+b^4)^2)$.

Let $A_m$ act on the unrestricted factor at input, with the same
threshold. The columns of $AW_K-W_K A_m$ are orthogonal. To see
this, fix the entire chain of boundary shapes. Distinct input
indices have orthogonal prefix vectors or orthogonal matrix units
in at least one block. Different chains have disjoint Young
support. The two observables only scale each chain. Thus the
norm is the maximum column norm, at most $O(1+b^4)$ by the last
estimate. If the unrestricted factor is elsewhere, conjugate
by a block permutation, which preserves the output shape.
The commutator with $I-2W_KW_K^\dagger$ is at most twice this
bound, also after translations or on coherent selectors. The
ideal phase decreases $A$ on the trivial input by order $n$
in the norm estimate of [the same proof](../reductions/mask-phase.md#7-linear-calls-even-for-arbitrarily-long-simultaneous-equality-tests).
Telescoping proves the asserted query bound.

One may also give free mixing within the entire sector of Durfee
size at most $d$, where $128d^2\le n$, plus transposed-shape
mixing elsewhere. With the [clipped potential of §8](../reductions/mask-phase.md)
the ordinary one-step probability is $O(d^2/n)$, so the exponential
moment is $\exp(O(d^2))$. The identical argument gives
$\Omega_\epsilon(n/(d^2+b^4))$ queries using the mixed input
of that section.
