# Fast terminal exchanges for separated groups of cells

15 December 2026. Here is a bounded-arity circuit for the actual
Young action of the [terminal exchange](spin-phase.md#5-a-reduction-to-fixed-terminal-exchanges)
on a class of skew suffixes. The circuit works for any known or
coherently supplied permutation of those labels. Both the position
permutation and the interlacing signs matter. Permuting the physical
box records alone would give a different matrix.

Let $b$ be the suffix length and $N$ an ambient size cap. Sort the
suffix cells by content and partition them into consecutive groups
$C_i$ of sizes $m_i\le h$, separated by content gaps at least two.
Write $L_i,U_i$ for their minimum and maximum contents. Assume
$$
             W=\sum_{i<j}\frac{m_i m_j}{L_j-U_i}\le\frac18 .    \tag{1}
$$
Then at clean operator error $\epsilon$, the proposed circuit costs
$$
             \boxed{\widetilde O(bh)}
$$
gates, where the tilde hides fixed polynomials in
$\log(2N/\epsilon)$. All addresses, group endpoints and memberships
can be coherent. The partition rule must be determined by the set
of cells, or supplied as a persistent control. It can for example
cut at a specified gap by sorting. No indexed memory is assumed.

For $b$ isolated corners spaced at least $8b(1+\log b)$ apart,
(1) holds and the cost is quasilinear in $b$. The theorem does
not require each group itself to be a set of corners. Arbitrary
internal skew representations are allowed. In particular it includes
noncommuting internal rotations interleaved with the corrections
between groups.

The argument replaces a reduced word of quadratic length by a
logarithmic number of *selected* deviations from induced actions.
The time and record of each deviation are recovered in both
directions. Section 5 gives an obstruction for the dense staircase
and explains the issue with simply enlarging the diagram. The
unrestricted terminal exchange remains open.

## 1. The induced action

Let $D$ be the Young action on the skew word. Let $B$ act by the
same adjacent generator when its two cells are in the same group,
and by the exact unsigned exchange when they are in different
groups. As in the [local skew model](../growth/skew-unit.md#1-an-induced-model-with-the-same-legal-orders),
all cross-group pairs are incomparable. A comparable pair would
have a connecting path of cells with content increments of absolute
value one. Thus every shuffle of legal internal orders is legal.
On group labels $B$ just moves every position to its destination.
Within each group apply the Young action of the permutation from
the input occurrence ranks to the output occurrence ranks. This
is the induced representation and describes the action of every
segment of an adjacent word.

One such segment, given its position permutation, costs
$\widetilde O(bh)$. Form the group-tag pattern, sort and take input
and output occurrence ranks. Within each group one can use a
length-$O(m_i^2)$ adjacent sorting schedule. To make this a fixed
circuit with varying group sizes, route groups of size in $(u/2,u]$
to $O(b/u)$ slots of length $u$ for each dyadic $u$ through the
first power of two at least $h$. The first bin contains singletons.
Sort the desired destination ranks with a fixed adjacent network,
retain the compare bits, and apply the corresponding generator
word in the order implementing that permutation. Inactive entries
at the end never participate. Each adjacent Young gate acts on
the two actual content records, with the orientation bit exposed
only for a legal exchange. Undo the compare scratch from the
original rank data. The sum of the padded charges is
$O(\sum_u bu)=O(bh)$. The group pattern is independent of the
internal rotations and invertible by the inverse position map,
so all sorting and routing controls clear.

For two different groups and axial difference $d$ (second content
minus first), the exact action on that incoming word is
$$
    D(s)=B(s)+\frac1d I+
            \left(\sqrt{1-d^{-2}}-1\right)\mathrm{SWAP}.       \tag{2}
$$
The scalar coefficients here are evaluated **before** acting.
Each correction is zero on equal-group pairs. Its modulus is
at most $1/(L_j-U_i)$ for the two groups $i<j$. The next sections
implement all terms with a specified number of corrections
without walking through all the adjacent gates.

## 2. Random access to a time boundary by one scan

Use a public padded word of $b^2$ times. Let $\pi(a)$ be the
destination of original wire $a$, all indices zero-based.
At stage $s$ move $v=\pi^{-1}(s)$ left into its final position,
leaving the unprocessed wires in original relative order. Scan
$a=b-1,\ldots,0$. Exchange $a$ and $v$ if $a<v$ and $\pi(a)>s$.
They are adjacent at this instant. All other slots are identities.
For $a<v$ their crossing, if any, is uniquely
$$
                 t=b\,\pi(v)+b-1-a,\qquad \pi(a)>\pi(v).
$$
The wire order at boundary $t=bs+c$ before the indicated slot
is also cheap. Put the completed wires first in destination order.
Of the remaining wires except $v$, keep the original order and
insert $v$ just after those with index below both $v$ and $b-c$.
At the final boundary the order is the destination order. This
formula follows by counting the still unpassed earlier indices.
Hence both the position permutation of *any* stretch and the two
slots of a selected crossing cost $\widetilde O(b)$ by sorting and
scans, including in superposition. In the fixed terminal exchange
take $\pi$ to be the appropriate cyclic shift.

Associate a group tag to each original wire. During a $B$ stretch
these tags are constant in wire coordinates. Even for a same-group
Young rotation the two tags are equal. At an off-diagonal correction
in (2) the tags also stay fixed. At a diagonal correction the
physical cells do not move, so the two wire tags **interchange**.
This is why a list of correction times sampled against the original
tableau and then kept fixed would be inadequate.

## 3. Matched forward and reverse choices

For each $i<j$ put $w_{ij}=2^{-\lfloor\log_2(L_j-U_i)\rfloor}$.
A choice consists of $i,j$, a rank among wires of each tag
(counted in original wire order), and one of the two corrections.
Give each such code weight $w_{ij}$. Their total is
$$
         Q=2\sum_{i<j}m_i m_j w_{ij}\le4W\le1/2 .
$$
Choose a code with probability $2w_{ij}$, padding the remaining
probability with a rejected symbol. This uses only
$\widetilde O(b)$ gates. For each $i$ and dyadic gap range
$[2^p,2^{p+1})$ find the range of $L_j$ in
$[U_i+2^p,U_i+2^{p+1})$ by sorted joins. Prefix counts of $m_j$
give its total number of wires. The record $(i,p)$ thus covers
twice $m_i$ times that count codes of the same weight, with the
rank within the range decoding $j$ and its local rank. Use a
common power-of-two denominator and a uniform raw integer.
Split each nonempty interval by code and keep the low offset
within the code's equal-size subinterval. This offset will be
passed unchanged to the reverse code. Every count and offset
has $O(\log(2N))$ bits.

For a given degree $l$, use $l$ fresh such selectors. Read the
chosen pair of original wires from the *current* tag ranks. Reject
a missing crossing or one at a time no later than the preceding
choice. Run $B$ up to this crossing, perform the indicated part
of (2) with success amplitude equal to its coefficient divided
by $w_{ij}$, and update the wire tags. This amplitude is in
$[-1,1]$. Keep separate success flags. After the last correction
run the remaining $B$ stretch.

Immediately after each correction recompute the ranks of the same
two wires in the new tags, ordered by tag, and retain the same
branch bit. This gives a reverse code of exactly the same weight.
Its ranks can differ from the input ranks. Given output tags and
reverse codes in reverse order, the same calculation rediscovers
the two wires, their crossing time, and the preceding tags and
forward code. Valid times now run strictly downwards. Thus on
success the map of tag patterns and codes is a partial bijection.
It is independent of all internal tableau rotations, and recovers
the raw selector integers including offsets. A reversible scan
of this inverse on output tags clears the old codes and all
routing scratch before testing the reverse selectors against
their uniform states. The scalar rotations are controlled by the
incoming contents and uncomputed as arithmetic before the physical
swap. Invalid paths have a persistent orthogonal rejection flag.
The success flags and selector tests can all use zero as their
success value.

Let $M_l$ be the degree-$l$ coefficient of the product of
$B(s)+z(D(s)-B(s))$ in circuit order. For every input pattern,
each nonzero ordered history occurs once at the code level.
The input and output selector overlaps per choice multiply to
$2w_{ij}$ after summing the offsets. Including the normalized
coefficient gives exactly twice the desired factor. The clean
block is therefore $2^l M_l$. In particular
$\|M_l\|\le2^{-l}$, with no dimension factor for coherent
superpositions. More precisely $\|M_l\|\le Q^l$ at fixed cells.
For $Q>0$ normalize the same abstract selector distribution by
$Q$ in the proof of this contraction, or restrict both sides to
the nonpadding selectors. At $Q=0$ there are no corrections.
This sharper estimate needs no additional physical operation.

## 4. Amplification, accuracy and application to the spin masks

Give degree $l=0,\ldots,L$ probability $2^{-l-1}$ with the
remaining tail flagged out. The same distribution on output
gives block $A=\frac12\sum_{l=0}^L M_l$. The error
$\|A-D(\pi)/2\|$ is at most $2^{-L-1}$. Act by the resulting
unitary and its inverse in one round of oblivious amplitude
amplification with the two clean-register reflections. With
the overall sign chosen positive the block is
$3A-4AA^\dagger A$. This is exactly $D(\pi)$ at $A=D(\pi)/2$.
A telescoping expansion for contractions bounds its error by
$15\|A-D(\pi)/2\|$. A compressed error $\eta$ from a unitary
target gives clean-vector error at most $\sqrt{2\eta}$ by
the real overlap bound. Thus $L=O(\log(2/\epsilon))$ suffices.
All reflections use a scan of the workspace. Controlled
lengths may use a padded schedule at maximum degree.

The address and weight calculations are exact integer operations.
For the scalar rotations one may use
$\sqrt{1-d^{-2}}-1=-d^{-2}/(1+\sqrt{1-d^{-2}})$,
where $|d|\ge2$ on a cross-group correction. Divide by the
known dyadic $w_{ij}$, clamp to the unit interval in modulus and
compute angles with squared precision near the endpoints.
The internal Young rotations have the same standard precision
budget. Inverse-polynomial shares of the target tolerance per
elementary gate and a gate hybrid give the stated approximation
including all adjoints. The total number of full scans and
induced calls is polynomial in $\log(2N/\epsilon)$.

For a terminal suffix of the staircase satisfying (1), **every
descendant suffix chosen after earlier exchanges** inherits the
same bound by intersecting each group with the remaining cell set.
Each surviving pair has no larger multiplicities and no smaller
gap. The largest group is still at most $h$. Therefore the entire
[spin selector recursion](spin-phase.md#5-a-reduction-to-fixed-terminal-exchanges)
on this suffix costs $\widetilde O(bh)$, once the sparse frame
rows are available. Gathering them from the public staircase
table once costs $\widetilde O(k+b)$ for staircase side $k$.
At every level the descendant lengths sum to $b$. Parent group
names and sparse frame data pass to children by joins to the
unchanged parent cell set. Allocate error $O(\epsilon/b)$ per
exchange and mask leaf. The controlled spin swap also inherits
this bound on an even number of such terminal axes.

## 5. What prevents the direct full-size substitution

The separation condition is substantial. If the sorted contents
are $x_1,\ldots,x_b$ and span $R=x_b-x_1>0$, every pair of
ranks differing by $d\ge h$ lies in different groups and
contributes at least the inverse of its actual distance to
the pair sum in (1). Thus for $h\le b/2$,
$$
 W\ \ge\ \sum_{d=h}^{\lfloor b/2\rfloor}
     \frac{(b-d)^2}{\sum_{i=1}^{b-d}(x_{i+d}-x_i)}
 \ \ge\ \frac{b^2}{4R}\sum_{d=h}^{\lfloor b/2\rfloor}\frac1d .
$$
We used Cauchy–Schwarz and counted each adjacent gap at most
$d$ times. On a staircase $R\le2(k-1)$, so even the square-root
of the side length is a significant boundary for separated
small groups. The full staircase has no content gap at all.
One large group gives back the quadratic schedule.

It is possible to enlarge the staircase and select a terminal
antichain of widely spaced original corners. But this changes
the output basis problem. In fact for **singleton groups** the
full problem of extracting one standard Young index from this
skew action is equivalent, up to quasilinear overhead, to the
unrestricted QFT of $S_b$.

To see this, at fixed cells average
$A_0=(1/b!)\sum_\pi D(\pi)B(\pi)^\dagger$. The above degree
bound gives a constant gap if e.g. $W\le1/16$, since
$\|D(\pi)-B(\pi)\|\le Q/(1-Q)\le1/3$. The same conclusion
holds for (1) by increasing the code precision: for this norm
argument use exact pair weights $1/(L_j-U_i)$, yielding the
abstract bound $Q'=2W\le1/4$. This uses only the contraction
proof at the end of §3. Then $A_0$ intertwines and its polar
factor is an exact isometric intertwiner. The controlled actions
needed for this average are available by §§1–4. Uniform
permutations cost $\widetilde O(b)$ by the
[permutation conversion](../../../NEW_METHODS.md#146-an-actual-peripheral-improvement-near-linear-permutation-encoding).
The [constant-gap polar construction](../growth/skew-unit.md#1-an-induced-model-with-the-same-legal-orders)
therefore changes between the two frames with quasilinear
overhead for bounded or polylogarithmic $h$. For singleton
groups every order is legal and $B$ acts as the regular
representation by permuting positions. A one-sided standard
index extractor on $D$ now gives a regular extractor, and the
[four-use decoder](../reductions/one-sided.md#3-four-uses-remove-all-opaque-multiplicities)
gives the full QFT. Conversely the full QFT after the inverse
polar gives such an extractor. Here the coordinate bit length
is assumed polylogarithmic in $b$.

This is a limitation of replacing an ordinary prefix by an
easy sparse skew suffix. It does not preclude a different
recursion using the complementary projective action.

The [dense reference](../../../experiments/terminal_exchange.py) and
[tests](../../../tests/test_terminal_exchange.py) check every wire boundary
through six labels, the bidirectional code map, full degree
coefficients and amplification, and the coded amplitude sum
on separated examples including a group with internal
two-dimensional Young mixing. They do not compile the complete
gate sequence.

## 6. Shifted terminal exchange and the Pin sign

The same construction applies to the [shifted spin generators](mixed-spin.md)
on the doubled Clifford model, under the slightly stronger
$W\le1/16$. The group tags here use **shifted** contents.
Write $\Gamma_i$ for the Clifford axes on the labels. For a
generator at slots $i,i+1$ write
$$
 v_i=(\Gamma_{i+1}-\Gamma_i)/\sqrt2,\qquad
 w_i=(\Gamma_{i+1}+\Gamma_i)/\sqrt2 .
$$
For consecutive shifted contents $x,y$ put
$q=x(x+1)/2,\ r=y(y+1)/2$ and
$$
 \alpha=\frac1{\sqrt{2}(\sqrt r-\sqrt q)},\quad
 \beta=\frac1{\sqrt{2}(\sqrt r+\sqrt q)},\quad
 z=\sqrt{1-\alpha^2-\beta^2}.
$$
In the convention $T_i=\alpha v_i+\beta w_i+zv_i P_i$,
$P_i$ exchanges the two physical cells when legal. The coefficient
$z$ is zero at a forbidden exchange. As usual all coefficients
are read on input. We have
$$
 T_i=v_i\left(\alpha I+\beta\Gamma_{i+1}\Gamma_i+zP_i\right),
 \qquad \alpha^2+\beta^2=\frac{q+r}{(q-r)^2}
                         \le\frac{2}{(x-y)^2}.
$$
Shifted contents are nonnegative. The bound follows from
$q+r\le(x+y+1)^2/2$. Any comparable pair is connected by a
path of neighbors in the shifted skew poset, so cross-group
cells are again incomparable.

**Remove the known lift once.** Factor the chronological product
as the product $V$ of all bare $v_i$ on the left, times the
interaction-picture evolution. Each parenthesis gets conjugated
by the inverse of the bare lift preceding it. A single $v_i$
permutes the Clifford axes by the adjacent swap followed by a
common minus sign. Thus in the parenthesis one simply replaces
$\Gamma_{i+1}\Gamma_i$ by $\Gamma_v\Gamma_u$, where $u,v$ are
the original wires at the left and right physical slots. The
common minus signs cancel. The spin factor on a cross-group
no-defect step is now the identity. The two corrections are
$\alpha I+\beta\Gamma_v\Gamma_u$ and $(z-1)P_i$. Their norms
are at most $\sqrt2/|x-y|$, so double the dyadic weights in §3.
The normalized first coefficient is a scalar attenuation times
a known plane rotation, since the Clifford product is anti-Hermitian
and squares to $-I$. The same selector and amplification bounds apply.

**Run the same-group steps without a full word traversal.**
Use wire coordinates for the cells during each no-defect stretch.
A guaranteed cross-group swap of positions then leaves the two
wire records unchanged. In any one group list the crossing times
of its at most $h$ wires using §2 and sort them, retaining only
times in the stretch. In wire coordinates the same-group gate
is the parenthesis followed by an unconditional swap of those two
records to account for the change of wire order. It is unitary
between the two legal instantaneous frames. For comparable cells
the unique order is updated by that final wire swap and its
Clifford rotation. For incomparable cells both orientations are
legal and the two-order block uses only their two records and
the one Clifford bilinear. Operators from different groups act
on distinct records with even Clifford products on disjoint
axes, so they commute.

For a bounded-arity implementation, route wire records by group
as in §1. Route the corresponding Clifford axes into group order
by conjugating with lifts of the sorting swaps. One lift of a
transposition of arbitrary axes $a,b$ is
$(\Gamma_b-\Gamma_a)/\sqrt2$. Its common sign on axes cancels
on every bilinear. A lift is a single generator times a plane
rotation. A generator or a product of two generators costs
polylogarithmic gates in the partial-parity encoding of
[the staircase construction](spin-phase.md#3-endpoint-transport-and-a-shortcut-for-the-whole-volume).
These controlled lifts are undone in reverse order, so no
projective sign is discarded.

Within a group use the ordinary adjacent network on its *occurrence
positions*, omitting all other wires. In the insertion word of
§2, restriction to any set of wires still processes mobile wires
in destination order, each crossing its predecessors in descending
original order. Hence this restricted network is precisely the
same left-insertion network on the group's ranks. The portion
inside the stretch is obtained by computing the original stage and
predecessor from those ranks. One must not pay an indexed scan
per event. In the local stage at rank $s$ the original destination
of that mobile wire is known from the sorted group list. The
predecessor's original index is read in the fixed descending
rank scan. Before starting the stretch, put records in their
order at its left boundary and use position axes in the same
order. At each active crossing, apply the parenthesis and advance
the axis frame by the neighboring bare lift, even when the physical
cells do not exchange. Equivalently execute $T_i$ directly
in the compressed group word. At the end remove the product of
the executed bare lifts in reverse, using the identical list
of adjacent positions. This costs $O(h^2)$ elementary local steps
per padded group. At a stage one can sweep the mobile wire past
its predecessors by **adjacent position** from its starting
position to its destination. The exact control for each sweep
position is described below. The product of bare lifts accounts
for the changing axes throughout. Restore the group axis order
and the original wire layout after the stretch.

To give the sweep controls explicitly, at a fixed local stage
compute the list of unprocessed predecessors of that mobile wire
in increasing original order by one stable compaction of the
group. It has length $l$. Its crossing with list position $j$
(zero-based, executed in descending order) is at adjacent group
position $s+j$. Compare that record's original crossing time
with both boundaries. The partial stage is therefore a scan
over fixed neighboring slots, with padding and inactive crossings
skipped. Compute and undo the list by sorting, once per stage,
with the same control list on the inverse bare sweep. Nothing
depends on the rotated internal cell order. In a dyadic group
bin the padded-size substitutions of §1 give total
$\widetilde O(bh)$ per stretch. A selected cross-group correction
itself can afford a scan of the entire packet.

**Restoring the last lift.** For a fixed terminal exchange the
public bare lift $V$ can be compiled with $O(b)$ arbitrary-axis
transposition lifts up to sign, using a cycle decomposition.
Fix its sign once by the following public polynomial-time sign recursion.
Track the lift of the current permutation as a product of at most
$b-1$ transposition lifts, each on the maximum unfixed label
and a smaller one. Commute the next transposition to that
label's factor using
$v_{ab}v_{cd}=-v_{(ab)c,(ab)d}v_{ab}$, where
$v_{ab}=(\Gamma_b-\Gamma_a)/\sqrt2$. Combine repeated maximum
labels by conjugation or cancel identical factors and recurse
on the smaller labels. Track orientation reversals and minus
signs explicitly. For clarity, to insert a factor $v_{ab}$ on
the left of an existing maximum-label factor $v_{im}$, move
it to the right via
$v_{ab}v_{im}=-v_{(ab)i,(ab)m}v_{ab}$ when $a,b<m$.
In this case the residual factor still has labels below $m$.
When $b=m$, $a\ne i$, use the equivalent right conjugation
$v_{am}v_{im}=-v_{im}v_{ai}$. For $a=i$ the two cancel.
If there is no maximum factor present, store the incoming one
when $b=m$ and otherwise recurse.
The lift sign also cancels outright in conjugations.
No coherent variable-permutation sign computation is required
for the fixed terminal exchanges here.

The [shifted checks](../../../tests/test_terminal_exchange.py) compare
each coefficient of the corrected word both with and without
factoring out the entire bare lift, including its sign, over
all four-wire permutations on examples with internal mixing.
They also check the sign recursion on every permutation through
six wires against the literal product of Clifford matrices.
