# One bit of the cyclic tower suffices for the full transform

A way to restart from [Beals induction](origins-tower.md) is to
keep a statistic of **all** the transversal digits and discard
their individual addresses. For $N$ even let
$$
 f(g)=(-1)^{\operatorname{maj}(g)}
     =\prod_{i=1}^{N/2}\operatorname{sgn}(g(2i)-g(2i-1)).
                                                               \tag{1}
$$
The major index sums the positions $a$ where $g(a)>g(a+1)$.
Its parity sees only odd positions.

**Reduction.** Use the [hybrid basis](frame-bridge.md#1-the-two-encodings)
$Y b^\lambda_{ij}=|\lambda,i\rangle b^\lambda_{jC}$, where
$b^\lambda_{ij}=F_N^\dagger|\lambda,i,j\rangle$ and $C$ is
column reading. Suppose we have a clean circuit on this code for
$$
             D Y|g\rangle=f(g)Y|g\rangle .                       \tag{2}
$$
Equivalently one may use the parity of intersections of chords
of a perfect matching around a circle, as shown below.
Take $N$ the next power of two at least $\max(n,8)$.
If (2) costs $A(N,\eta)$ at clean operator error $\eta$,
the full two-index Young QFT costs
$$
 O(\log^2 N)\, A(N,c\epsilon/\log^2 N)+\widetilde O(n).       \tag{3}
$$
Here $c>0$ can be an absolute constant. There are no controlled
calls to (2), no variable subset inputs to it and no assumed
access to an unknown permutation as an oracle. Arbitrary
superpositions and references are allowed. The reduction leaves
construction of (2) open. It can help only if that operation is
synthesized directly on the code.

## 1. How the bit arises

Choose $t_m=(m,m-1,\ldots,1)$, the inverse long cycle.
Every permutation has a unique expansion
$g=t_N^{a_N}\cdots t_2^{a_2}$ with $0\le a_m<m$.
Strip off the top factor using the image of the final letter.
The cyclic convention in [the digit algorithm](origins-tower.md)
uses the opposite generator, so negate its exponents modulo $m$.
[Adin and Roichman, Claim 2.1](https://arxiv.org/pdf/math/0002245#page=5)
give $\sum_m a_m=\operatorname{maj}(g)$ in the inverse-cycle
convention. This identifies (1) as the binary sum of the
parities of the individual tower digits.

There are two tempting but incomplete shortcuts.

* Fourier transforming all the cyclic digits separately is
  inexpensive by [arbitrary-modulus Fourier circuits](https://arxiv.org/abs/quant-ph/9812060).
  The resulting change to Young coordinates has columns
  $$
      \bigoplus_{\lambda\vdash N}\sqrt{d_\lambda}\,
       \operatorname{vec}
       \left(P^\lambda_{N,r_N}\cdots P^\lambda_{2,r_2}\right),
 \quad P^\lambda_{m,r}=\frac1m\sum_{a=0}^{m-1}
           e^{-2\pi i ar/m}\rho_\lambda(t_m^a).                 \tag{4}
  $$
  This follows by expanding the product and using $\prod_m m=N!$.
  [Kraśkiewicz–Weyman's rule, stated in Swanson, Theorem 2](https://arxiv.org/pdf/1701.04963#page=2)
  counts the dimension of the last cycle eigenspace by tableau
  major index modulo $N$. It does not give an orthogonal change
  of basis, nor does it make the projections at adjacent levels
  commute. On the standard two-dimensional representation of
  $S_3$, a reflection interchanges the nontrivial eigenspaces
  of the three-cycle. The squared overlap of either line with
  either reflection eigenline is $1/2$.
* Multiplying each digit by its parity sign is easy when one
  still has the digits. The required action in (2) is on the
  transformed state. Even $f$ itself is not a linear character
  of the product of cyclic groups because of the odd moduli.

There is a useful second form. Join each pair of successive
images $g(2i-1),g(2i)$ with a chord. Write $c(g)$ for the
number of crossing pairs of chords. Then
$$
                 f(g)=\operatorname{sgn}(g)(-1)^{c(g)} .        \tag{5}
$$
Sort within each pair. The removed inversion parity is $f$.
Between two sorted pairs the inversion count is odd precisely
when their endpoints alternate. In every query below the two
phases are evaluated at $g u$ and $g v$ with known permutations
$u,v$. The extra factor in (5) is just $\operatorname{sgn}(uv)$,
computable by sorting or cycle counting, including when the
controls are coherent. Thus either phase suffices without a
separate sign-of-$g$ circuit.

## 2. A matching query reads many circular comparisons

Abbreviate $\widetilde g=Y|g\rangle$. To send $g$ to $gu$,
apply **left** multiplication $h\mapsto u^{-1}h$ on the physical
bank. This acts on the first index of $b^\lambda_{jC}$ by
$\rho_\lambda(u)^\mathsf T$ and leaves $C$ alone.
Left adjacent transpositions act by Young's two-term rule on
the displayed tableau. Each operation including coherently
specified right relabelings costs $\widetilde O(N)$ by reversible
sorting and the ordinary Young matrices.

For distinct positions put $e_{ab}=[g(a)>g(b)]$ and
$$
       t(a,b,c)=e_{ab}\oplus e_{ac}\oplus e_{bc}.
$$
This bit distinguishes the two orientations of a triple on
the ordered circle of values. It is invariant under cyclic
rotation of the triple and toggles under reversal.

For four positions form the two ordered pairings
$(a,c),(b,d)$ and $(a,d),(b,c)$. The ratio of their signs is
$$
              (-1)^{t(a,b,c)\oplus t(a,b,d)} .                 \tag{6}
$$
One call to $D$ under a fixed first pairing and one adjoint
call under the pairing selected by a control bit implement
(6) conditioned on that bit. Each relabeling is undone. Use
disjoint quadruples in parallel and pair the remaining
positions identically. Hadamards on the controls before and
after the phase return **every** orientation difference.
This is an exact Walsh query with two calls, independent of
the number of quadruples.

For two arbitrary triples, align any common entries by permutations
with known signs and replace the differing entries one at a time.
At most three differences (6) give the relative orientation.
For a list of disjoint triples, compare consecutive triples
along a chain, in two rounds for the two edge parities. Compare
the first triple separately with $(1,2,3)$. A prefix XOR now
returns the orientation of every triple relative to this
fixed one. This convention chooses one of the two global
directions of the circle consistently for the whole computation.
There are at most 18 phase calls per parallel layer, before
reversing any scratch. No absolute orientation was assumed.

## 3. Sorting without querying one anchor many times

A fixed pivot cannot appear in many triples of the same
layer. Instead merge circular lists in a balanced binary tree.
Lists of one or two positions are already cyclically sorted.
Merge two lists of length $b\ge2$ as follows.

1. Mark the first and opposite entries of each list. Sort the
   four marks circularly in constant many triple comparisons,
   choosing the first mark as the local start.
2. Locate each foreign mark in the other list. Cut that list
   at its first element. One triple using that element, the
   foreign mark and the current midpoint suffices at each step
   of binary search. This takes $O(\log b)$ layers, since
   there are four searches per merge and distinct tree nodes
   are disjoint.
3. The four gaps between successive marks each contain two
   sorted sublists. Each sublist has at most $b/2-1$ elements.
   Thus at most $b-2$ elements lie inside any gap, with more
   than $b$ witnesses outside it. Compare two elements of the
   gap using **any** outside witness as the first element of
   their triple. All such witnesses give the same linear
   order inside the gap.
4. Merge each pair of sublists with a bitonic merge network.
   Pad each to a common power of two with upper sentinels
   and reverse the second padded list. At each comparator
   layer give every live comparison a distinct outside witness
   using their respective array ranks. Handle the four gaps
   in separate passes. Sentinel comparisons need no queries.
   Depth is $O(\log b)$, as in the [bitonic merge construction](https://disco.ethz.ch/courses/fs20/podc/lecturenotes/chapter8-2on1.pdf).

Concatenating marks and merged gaps gives the parent list in
the selected direction. At any one comparator or search layer
the total capacity is $O(N)$. Prefix counts, sorting and
broadcast joins implement all rank selections, control layouts
and path bookkeeping with $\widetilde O(N)$ gates. Searches
can use a public number of rounds, padding inactive nodes.
Keep comparison outcomes on a reversible tape. No step
sorts the hidden state in place. Ideal queries return it
unchanged after the right permutations are reversed.
Summing over tree levels gives $O(\log^2 N)$ batches.

### Recovering the actual labels

Write $v_i$ for the sorted positions in cyclic order, with
indices taken modulo $N$. On the original state the bit in
(6) is one for every window
$$
    (a,b,c,d)=(v_i,v_{i+2},v_{i+1},v_{i+3}).
$$
Indeed $c$ and $d$ lie on opposite arcs between $a$ and $b$.
Apply the left transposition $(1,2)$, query these windows on
the changed state, then undo the transposition. Only the
comparison between the positions of one and two can change.
The four edges used by (6) are $ac,bc,bd,ad$. The first three
are exactly the consecutive edges of the window. The last
is never a neighbor edge since $N\ge8$. Thus, if the swapped
positions are $v_j,v_{j+1}$, the bit vanishes exactly at
$i=j-2,j-1,j$. The last zero in this cyclic run identifies the
edge. Partition the windows by $i\bmod 4$ for four disjoint
batches costing eight phase calls in total.

Repeat with $(2,3)$. The intersection of the two edges
gives position two. From position one follow the original
circle through position two. Distances now give every value,
using ranks in the saved list and one modular subtraction in
the chosen direction. This last step is a parallel computation.

Copy the result and reverse the decoder. This realizes
$\widetilde g|0\rangle\mapsto\widetilde g|g\rangle$ coherently.
For a slower independent check one can sort after each swap.
On the four vertices touched by the symmetric difference of
the old and new adjacency sets, the swapped pair is the unique
common edge. The check uses only undirected adjacencies.

## 4. From copying to a clean transform

A way of preparing the identity column is unnecessary. Start
in the trivial block, which is the uniform sum of the hybrid
columns. Copy its hidden $x$, multiply an external input $h$
by $x^{-1}$ on the left, then uncopy. Matrix multiplication
gives the resulting isometry
$$
 |h\rangle\mapsto\frac1{\sqrt{N!}}\sum_x\widetilde x|x^{-1}h\rangle,
 \qquad
 b^\lambda_{ij}\mapsto |\lambda,i\rangle
     \frac1{\sqrt{d_\lambda}}\sum_l b^\lambda_{lC}\otimes b^\lambda_{lj}.
$$
The remaining vector is independent of $i$. This is precisely
the one-sided intertwiner used in the [four-use decoder](../reductions/one-sided.md#3-four-uses-remove-all-opaque-multiplicities).
Restrict to the first $n$ slots for a padded input as in
[the hybrid reduction](frame-bridge.md#5-a-physical-second-index-and-a-standard-first-index).
The inverse and all workspace erasures are included in (3).
By telescoping against ideal intermediate states, every phase
error costs at most $\eta$, including entangled controls.
The conclusion assumes uniform clean error on the code.
The weaker averaged-error hypothesis of the fixed-cut reduction
does not automatically apply to adaptive comparisons.

## 5. What this changes

The historical tower asks for every insertion separately. This
target asks for one fixed Boolean function on the whole tower.
All pairing choices are made by routing physical labels outside
the hard gate. The phase is independent of how a permutation is
decomposed once the pair positions are specified.

Two natural shortcuts fail.

* **Using the translation sign.** On four letters the actual
  phase sends the uniform column to squared mass $8/9$ on
  $(2,2)$ and $1/9$ on $(1^4)$. The permutation sign alone
  would give the latter block with certainty. The [pair spectrum](origins-pairs.md)
  gives exact asymptotics for the most tempting small-rank truncation.
* **Replacing the decoder with random nonadaptive probes.**
  For two hidden permutations differing by the adjacent values
  one and two, the sign in (1) changes only when their positions
  are paired. A uniform random pairing sees this with probability
  $1/(N-1)$. Its average coherence factor is $1-2/(N-1)$,
  so logarithmically many independent such probes barely
  affect that coherence. The sorted circle followed by two
  chosen value swaps is essential to this particular decoder.

The [reference](../../../experiments/origins_major.py) checks
orientation differences by evaluating the character on single
control bits. [Tests](../../../tests/test_origins_major.py)
also check arbitrary masks, inversion conventions, the cyclic
word identity, merges and final recovery. These computations
verify the classical and finite-dimensional parts of the
reduction. They do not implement (2) at the desired cost.

## 6. A limit of the averaged-error strategy

For this phase there is a sharper issue than the slow decay of
random probes. The averaged guarantee of [the fixed-cut
construction](frame-bridge.md) cannot simply be substituted in
(3). Here is a counterexample, even allowing many choices of left
translations.

Consider a hidden-label copier that uses arbitrary work gates
and phase queries **conjugated** by translations. Each query
leaves the hidden label unchanged, as in §§2–3. On work basis
value $z$ the query has phase $f(u_z g v_z)$. Allow arbitrary
right translations $v_z$ and up to $L$ layers of disjoint
adjacent value swaps in each $u_z$. Even controlled queries are
allowed. Assume $2L+2\le N$. Pick adjacent labels $a,a+1$ with room on both
sides. Put $B=[a-L,a+1+L]$ and let $f'$ omit the factors
of (1) for which **both** matched values belong to $B$.
This is a perfectly clean unitary phase. For a uniformly
random permutation the chance of even one such matched pair
is at most $\binom{2L+2}{2}/(N-1)$ by the union bound. On
every density matrix invariant under right translations,
including each fixed displayed vector with maximally mixed
physical index, the squared error is therefore at most
$$
         4\binom{2L+2}{2}/(N-1).                              \tag{7}
$$
Indeed the group diagonal of such a density is exactly uniform.

Yet the modified queries induce exactly the same work unitary
for $g$ and $(a,a+1)g$. For every $z$ the values
$u_z(a),u_z(a+1)$ lie in $B$. Interchanging them affects no
comparison to an outside value since $B$ is an interval, and
all internal comparisons are omitted. Thus even with arbitrarily
many queries, at least one of the two labels is copied correctly
with probability at most $1/2$.

**Concentration required even with exact gates.** Suppose an
ideal $T$-query copier succeeds with probability at least $3/4$
on every input. Draw $g$ uniformly, and let $q_j$ be the
distribution on permutations presented to phase $j$ by this
ideal algorithm, including its coherent controls. Inactive
branches may be given any dummy permutation. Let $E_B$ be the
event of at least one internal pair. Comparing with the modified
algorithm, the average difference in correct-output probability
is at least $1/4$ by pairing the inputs. Telescoping on the
ideal states, using the norm bound on each phase difference
and Jensen's inequality, gives
$$
   \frac14 \le 2\sum_{j=1}^T\sqrt{q_j(E_B)} .
$$
Hence at some query $q_j(E_B)\ge 1/(64T^2)$. If every $q_j$
is bounded by $K$ times uniform, then
$$
                 K\ge \frac{N-1}{64T^2\binom{2L+2}2}.          \tag{8}
$$
With polylogarithmic $T,L$ even a polylogarithmic density
inflation cannot suffice for this query model. This also
explains why easy marginal mixing arguments run into trouble.

The result concerns the conjugated calls above. In particular
it gives no lower bound for circuits that allow interference
between different translated hidden states. It leaves open a
phase construction with stronger error control on the specially
selected matchings, or a decoder with different access to the
two banks. The [pair spectrum](origins-pairs.md#4-how-much-transfers-to-other-inputs)
gives a quantitative estimate for inputs of bounded density.
