# Two mixed singlets give the square exchange weights

This is the link between [the mixed Schur route](origins-duality.md)
and the [square auxiliary](merge-square-frame.md). The two linear
factors of $1-c^2/q^2$ have **separate** physical realizations.
Joining them with one alternating sign turns growth into the
creation of distinct ordered pairs of colors. Section 2 implements
a run of insertions. Section 3 goes further. Repeated pairs
implement the complementary exchanges, giving a quasilinear
circuit for **both outcomes of the ordered product on fresh,
fixed matches** in this encoding.

## 1. The encoding

Use $h\le k\le q$, $q$ colors, and $Q=q^2$ color pairs. A
permutation acts on strings by $(\pi x)_i=x_{\pi^{-1}(i)}$.
Keep two external color lists and one interior exterior power.
With $z_i=(x_i,y_i)$, put
$$
 R_h|\pi\rangle
    =q^{-h}\sum_{x,y\in[q]^h}
      |\pi x,y\rangle\otimes |z_1\wedge\cdots\wedge z_h\rangle .  \tag{1}
$$
A repeated pair gives zero. Otherwise the last ket is the sorted
list with its sorting sign and has norm one. The empty case has
amplitude one.

For the rank-$q$ map $V_h$ of [the singlet construction](origins-duality.md#2-the-two-physical-bases-of-the-singlet),
write $G=V_h^\dagger V_h$, $E=V_hG^{-1/2}$. Define
$S|\pi\rangle=\operatorname{sgn}(\pi)|\pi\rangle$ and
$$
 \Delta|\pi\rangle=(h!)^{-1/2}\sum_{ab=\pi}|a,b\rangle .
$$
After interleaving the two internal lists and identifying
normalized antisymmetric tensors with exterior lists,
$$
           R_h=(V_h\otimes V_h)(I\otimes S)\Delta.              \tag{2}
$$
Indeed the two vectorized permutations have lists $(a t,t)$ and
$(b y,y)$. Write $t=b x$. Then $a t=\pi x$ and the two inner
lists are simultaneously permuted by $b$. The sum with its sign
is exactly the normalized antisymmetrization in (1), including
the cancellation at repeated pairs.

Consequently
$$
 \begin{split}
 H_h=R_h^\dagger R_h
   &=G(SGS)=\prod_{i=1}^h (I-J_i^2/q^2),\\
 C_h=R_h H_h^{-1/2}
   &=(E\otimes E)(I\otimes S)\Delta .                           \tag{3}
 \end{split}
$$
Here $J_i=\sum_{j<i}(j,i)$ in the right regular action.
To see both identities, any central convolution on either
factor of $\Delta$ pulls back through it to the same convolution
on the input. For the first factor use left convolution, for
the second right convolution. This also holds for positive
square roots. Sign conjugation negates transpositions, giving
the product in (3). The resulting Gram is exactly the old square
Gram divided by $q^{2h}$. This is an alternative realization of
the red-edge permutation, with no need to store a $q^2$-slot
ordinary square. Matching the Gram alone would not implement the
other parts of the exchange.

**Gate costs.** Uniform permutations, their multiplication and
signs in (2) use reversible sorting and the
[whole digit conversion](origins-tower.md#4-quasilinear-reversible-extraction-and-restoration-of-all-digits).
To compress an antisymmetric tensor sort the records, remove
the known permutation parity, then unprepare the uniform
permutation of the records. This works on superpositions.
Thus (3) gives a clean $\widetilde O_\delta(k)$ circuit for
$C_h$ and its inverse for the common rank schedule of the
[singlet encoder](origins-duality.md#6-recursion-precision-and-a-numerical-check)
at public capacity $k$, $q=O_\delta(k^{1+\delta})$ for each
fixed $\delta>0$. The same conclusion holds with the simpler
quadratic rank. We have no such encoder bound here at $q=Ck$.

Even at power-of-two $q\ge k$ of polynomial size one can
**reflect about the image** with quasilinear cost. In expanded
coordinates impose the two mixed singlet projectors and the sign
projector on the simultaneous interior slot action. They commute.
Before imposing the sign, $E\otimes E$ identifies the two
singlets with two regular spaces. The inner slot action sends
$(a,b)$ to $(a u^{-1},u b)$, up to choosing the inverse
parameter. Each free orbit has fixed product and the sign line
in it is exactly $(I\otimes S)\Delta|\pi\rangle$. This proves
that the intersection is the image in (3). Apply the
[Pauli projector](origins-duality.md#3-a-quasilinear-projector-with-no-path-readout)
to each factor and use the uniform signed average of
simultaneous slot permutations for the third projector. Fresh
work gives a block for their product and conjugating the
zero-work reflection gives the claimed approximate reflection.

## 2. A whole run of off-diagonal factors

Let $a_z^\dagger$ append $z$ on the right of a wedge, including
the sign on sorting. Define
$$
           W_h=\frac1q\sum_{z=(u,v)} |u,v\rangle_{\rm new}
                                  \otimes a_z^\dagger .
$$
The new $u,v$ go at the ends of the two external lists. Let
$\iota$ extend a permutation by fixing the new positions.
Inspection of (1) gives
$$
 W_h R_h=R_{h+1}\iota,\qquad
 W_h^\dagger W_h=(1-h/Q)I .
$$
The second equality counts unoccupied colors and holds on the
whole degree-$h$ exterior space. Substituting (3), commuting
the first $h$ Gram factors through padding and cancelling gives
$$
 W_h C_h=C_{h+1}\sqrt{I-J_{h+1}^2/q^2}\ \iota .                \tag{4}
$$
Exactly the off-diagonal block of the normalized square star
$B_{h+1}/q$ occurs, restricted to the new match being fixed
before the flip. The new box may mix with all previous red
partners. This is an operator identity on the old permutation,
with no constraint on its Young shape or reference.

For a run from size $h$ to $k$ put
$$
 p_{h,k}=\prod_{j=h}^{k-1}(1-j/Q),\qquad
 T_{h,k}=\prod_{i=h+1}^{k}\sqrt{I-J_i^2/q^2}.
$$
Then
$$
   \frac{W_{k-1}\cdots W_h}{\sqrt{p_{h,k}}}\ C_h
            = C_k\frac{T_{h,k}\iota}{\sqrt{p_{h,k}}}.          \tag{5}
$$
The normalization on the right is exact. For $q\ge k$ even
$p_{0,k}$ is at least $1-\binom{k}{2}/q^2>1/2$. This constant
success estimate is for the specified input subspace.

**One batched circuit.** On an occupied interior list of size
$h$, generate a uniform ordered sample of $k-h$ distinct names
among the $Q-h$ unoccupied names. Append the two halves of each
sampled name to the respective external lists. Merge the names
into the sorted interior list with the parity of the sorting
permutation. This is the left side of (5) and has
$\widetilde O(k)$ gate cost for polynomial $q$. There is no
loop of $k$ successive searches through the occupied set.

Here are details for implementing the sample without accessing a
large table.

1. In the initially abstract list of $Q-h$ available names, use
   independent uniform deletion ranks with moduli $Q-h,Q-h-1,
   \ldots,Q-k+1$. Use reversible preparation of uniform intervals
   by binary range splitting. Its gate cost per modulus is
   polylogarithmic in $k,q$ and inverse error.
2. Convert deletion ranks to names by the inverse
   [stable-digit construction](origins-tower.md#4-quasilinear-reversible-extraction-and-restoration-of-all-digits),
   keeping only the $k-h$ factors. Each factor still has a
   constant number of integer translation pieces even when
   the ambient length is $Q-h$. At the root evaluate just the
   final $k-h$ positions, in deletion order, by a sorted join.
   Convert ranks in the complement to actual names by another
   join against the $h+1$ gaps of the occupied list.
3. The new external records determine the ordered sample.
   Together with the final interior list they determine the
   old list by set subtraction. To recover each original
   deletion digit, subtract from its initial available rank
   the number of earlier smaller sampled names. Those counts
   follow by a balanced split of the sample in time and sorted
   prefix counts across the two halves at each node. This
   reversibility permits clearing all scratch and the old
   list. Compute the sorting sign by the same inversion counts.

Thus (5) also gives the normalized isometry on ordinary
permutation inputs whenever both $C_h,C_k$ are available at
quasilinear cost. At the linear ranks the physical operation
inside the exterior representation is still quasilinear.
The [tests](../../../tests/test_origins_duality.py) enumerate
wedges through three letters, check both Gram factorizations
and compare a batched extension with the directly constructed
columns.

## 3. Both outcomes for a run of fresh matches

There is a stronger circuit than (5). Let the initial $h$ red
edges have an arbitrary, possibly entangled, matching encoded
by $C_h$. Give each subsequent source $i=h+1,\ldots,k$ its
own known blue partner $i$. Other known orders can be handled
by relabeling. Encode a partial matching by listing its blue
edges explicitly and using $C_r$ on its $r$ red edges, with
source and target names independently ranked in increasing
order. Denote this direct-sum encoding by $\mathcal C$.

**Claim.** In these coordinates one batched circuit implements
the entire isometry
$$
        \mathcal C\,(B_k/q)\cdots(B_{h+1}/q)
             \big|_{\text{initial red matching, fixed fresh partners}}
                                                                  \tag{6}
$$
from an already encoded input, for the
[normalized square stars](merge-square-frame.md#1-one-star-of-transpositions).
It costs $\widetilde O(k)$ bounded-arity gates at polynomial
$q\ge k$. Both the flip and the no-flip branches occur.
There is no postselection, normalization loss or address tape
left over. The inverse works on the image. This statement does
not cover arbitrary initial bits or unknown fresh partners.
With §1's encoder schedule, the input and output can also be
ordinary compressed colored permutations at quasilinear cost.

### Why the no-flip outcome is a target replacement

Just before step $i$ there are $r$ red sources and a set $T$
of $r$ red targets. The source $i$ is still blue and matched
to $i$. It has never participated in an earlier exchange.
Thus its diagonal term in $B_i/q$ is $+J_i/q$. On a red
permutation $\pi$, sum over the old target $u\in T$ of the
source exchanged with $i$. In that summand record blue edge
$(i,u)$ and rename target $u$ to $i$ in the red matching.
The red sources are unchanged. For each basis permutation the
change from summing over sources to summing over targets is
bijective. The resulting formula is linear on all inputs.

The encoder $C_r$ intertwines red target permutations with
literal permutations of the first external list. This is
immediate in (1) and survives the central polar correction.
The replacement therefore just routes the external color at
target $u$ to target $i$. It carries no exterior sign.
The flip branch is (4), because $i$ is last in both active
orders. In particular both amplitudes can come from one
uniform draw in $[Q]$.

### The circuit

For an interior basis list $S$ give each occupied pair a
different owner among the current red targets. Initially
match the sorted list to targets $1,\ldots,h$ in order.
These owners are bookkeeping devices. They need not equal
any hidden red permutation. Generate $k-h$ independent uniform
names $z_i=(x_i,y_i)\in[q]^2$ coherently.

* On a **new** name, insert it into the wedge with the sorting
  sign, add external color $y_i$ at source $i$ and $x_i$ at
  target $i$, and set the owner to $i$. The new edge is red.
* On a **repeated** name, let $u$ be its current owner.
  Output blue edge $(i,u)$, move the external target color at
  $u$ to $i$, and replace the owner by $i$. Leave the interior
  list and the external source colors unchanged.

Every draw has amplitude $1/q$. On a basis component the sum
over unused names is exactly $W_r$. Summing over all occupied
names sums once over every active target, giving precisely the
no-flip term above. The owner bijection can be arbitrary and
can depend on the past. To see why this freedom is coherent,
induct on the remaining draws as a formal sum of output
vectors, with the owners omitted. The empty suffix is independent
of the owners. Given independence for a shorter suffix, every
current replacement has the same future linear map for every
choice of the updated owners. Summing the current terms then
gives the same answer for every old bijection. This proves the
operator identity provided we can erase the draws and all
bookkeeping coherently.

**Parallel evaluation.** Give the initially occupied names
timestamps $1,\ldots,h$. Append the draws with timestamps
$h+1,\ldots,k$ and sort by (name, time). Each equal-name run
has the following description.

1. Its first record either holds an initial target or creates
   one new red source. Each later timestamp $i$ outputs the
   blue edge $(i,u)$ where $u$ is the previous timestamp.
2. The external target color from the first record moves to
   the last timestamp. Keep the old source colors and append
   the new ones in time order. The final interior list has
   one entry per run.
3. The total sign is the parity for sorting the initial names
   followed by the first occurrences of new names in time
   order. Repeats contribute no sign.

**Inverse on the records.** Each output blue edge $(i,u)$
specifies an arrow $u\to i$. They form increasing chains.
Include singleton chains. Their first vertices are the red
sources and their last vertices are the red targets. Route
the external color at each last vertex back to the first.
For a first vertex $i>h$ its recovered target color and its
source color give exactly the name created at $i$. Remove all
these names from the final interior list. What remains is the
initial sorted interior list, whose entries go to the first
$h$ timestamps in order. Every later vertex inherits the name
of its chain's first vertex. This recovers the complete draw
string, the old colors and the old list. In particular no
matching between individual halves of equal-colored pairs
has to be guessed.

The forward map and this inverse use a constant number of
sorts and scans plus $O(\log k)$ rounds of pointer doubling
by sorted joins for chain endpoints. Apply the sign, compute
the result, then use the inverse data map to clear the input
and draw registers. Valid records have a unique inverse even
when the old external colors repeat. All operations can be
padded and controlled on the current lengths. This completes
the circuit proof of (6), subject to the usual synthesis of
uniform intervals. The individual exchanges were used only
for the proof.

The [reference](../../../experiments/origins_square.py) and
[tests](../../../tests/test_origins_duality.py) compare this
rule with a sequential sum that reassigns all owners in sorted
order at every step, and independently with the actual
$J_i/q$ and positive matrix square root in red permutation
coordinates. Through $k=q=4$, $h=2$ the checks include an
unequal signed superposition of the two old permutations and
the inverse on every enumerated record.

## 4. The next failure is a coherent choice of matches

Allow arbitrary assignments of the fresh partners, consuming
their labels. Already for $h=0$, concatenating all the columns
of (5) has Gram $H_k/p_{0,k}$, with no reason to equal the
identity. On the row irrep the unnormalized eigenvalue is
$$
  \prod_{j=0}^{k-1}(1-j^2/q^2)
          \le \exp\left(-\frac{(k-1)k(2k-1)}{6q^2}\right).
$$
At $q=\Theta(k)$ this is exponentially small. Yet a single
permutation column has squared norm $p_{0,k}>1/2$. The Gram
has at least one eigenvalue that large by its trace. Thus even
the condition number is exponential in this regime. Keeping a
coherent placement register while routing the external lists
does not erase it.

This is a failure of the all-insertion strategy in §2.
The full product in (6) is unitary before restriction. Its
other outcomes must restore the missing norm. However, with
unknown initial partners, the arrows in §3 join source
timestamps to **target names**. Turning those names back into
timestamps requires just the correspondence one wants to
erase. For example, with no old edges, two new distinct
pairs $(x,y_1),(x,y_2)$ with the same first color and no
repeats give identical final physical records under either
assignment of the two targets. Even with the draw string known
the classical inverse fails. This does not rule out cancellation
or interference between different draws and different outcomes.

The next concrete problem is to consume that unknown
correspondence using the no-flip branches. An arbitrary incoming
red bit would also introduce the negative diagonal and a
removal term. The [earlier transport](merge-square-frame.md)
has its own large-side hypothesis. Neither result supplies
[the independent packet merge](frame-packets.md).

## 5. The exact sum when the fresh partners are unknown

For $h=0$ one can isolate the missing operation without a draw
register. Start with $k$ blue edges, matched by an arbitrary
$\pi$. Let $\mathcal P$ run over **set partitions** of $[k]$.
Write each block in increasing order $j_1<\cdots<j_s$. For
this block put into the output

* a red source $j_1$ with final target $\pi(j_s)$,
* blue edges $(j_a,\pi(j_{a-1}))$ for $a=2,\ldots,s$.

Write $b(\pi,\mathcal P)$ for the complete list of blue edges,
and $\sigma(\pi,\mathcal P)$ for the red matching in increasing
ranks of the remaining sources and targets. With $r=|\mathcal P|$
inside each summand, the exact output in exterior coordinates is
$$
 \boxed{\displaystyle
 \sum_{\mathcal P} q^{r-k}\,
       |b(\pi,\mathcal P)\rangle
       R_r|\sigma(\pi,\mathcal P)\rangle .}                     \tag{7}
$$
Here the blue list includes the active masks and $R_r$ is
the **raw** map (1). At each step, insertion starts a new
block and applies $W$, which extends $R$ exactly. The no-flip
choice extends one old block, replacing its last target and
contributing $1/q$. These are all set partitions exactly once.
For arbitrary $\pi$ apply the physical target relabeling to the
identity-input calculation. It commutes with the right exchange
operators. Linearity gives (7) on superpositions with **no**
copy of $\pi$ retained. This is a formula, with no efficient
implementation of the sum implicit.

For an individual $\pi$ the blue list determines the partition
by inverting $\pi$ along the chains. Thus distinct partitions
give orthogonal summands. Their squared weights add to one by
the elementary occupancy identity
$$
       \sum_{r=1}^k {k\brace r}\,(Q)_r^{\rm fall}=Q^k,
$$
where the braces denote Stirling numbers of the second kind.
For superpositions the list by itself can cease to determine
the partition. Erasing a separately retained partition could
then discard necessary interference.

**Where the smallest ambiguity is repairable.** For $k=2$
we have $H_2=(1-1/Q)I$. Use a single rotation with amplitudes
$\sqrt{1-1/Q}$ and $1/q$. The all-red outcome runs $C_2$ on
$\pi$. The other outcome emits $(2,\pi(1))$ in blue, leaving
the target $\pi(2)$ for the sole red source and using $C_1$.
In either branch the input labels can be consumed. The output
masks clear the rotation bit. These constant-size encoders are
available at bounded $q$ directly and for large power-of-two
$q$ from §1. Thus the two-slot ambiguity is an obstruction to
the classical inverse only.

At $k=3$,
$$
 J_3^2=2I+(123)+(132).
$$
Its eigenvalue is four in the row and column and one in the
standard representation. The all-red squared weight therefore
changes from $(1-1/Q)(1-4/Q)$ to $(1-1/Q)^2$. A single
input-independent rotation followed by an isometry in each
outcome cannot work even here. This is the first instance
where a correction must account for the input representation.
The question for growing $k$ is how to implement (7) without
first reading that representation or retaining the partition.
