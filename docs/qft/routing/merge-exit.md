# Separating two long rows and correcting the output on physical matchings

**Update.** The [joint transport construction](merge-joint-transport.md)
uses the coordinates, sign and output projection here to
give a proposed quasilinear circuit on every balanced signed input.
The estimates below describe earlier partial ranges and the
obstruction for a common rotation angle.

Work at $p=k$ after the parity twist. In the remaining
[small-hole region](merge-cone.md), write
$$
 \lambda=(b,\rho),\quad b=k-h-l,\quad l=|\rho|,\qquad
 \alpha=(k-r,\eta),\quad\beta=(k-r',\zeta).
$$
Take $h,r,r'\le c k\log L/L$, $L=2+\log(k+2)$, for a
sufficiently small constant as in the
[incoming decoder](merge-peel-wide.md#8-low-holes-to-a-physical-tail-matching).
By interlacing $0\le r-l,r'-l\le h$.

**Proposed quasilinear physical gate.** The strongest simple
range below has $h,r,r'$ all at most a sufficiently small
constant times $k^{4/5}$, with no tail-shape restriction.
The more general bounds are (9) and (15), usable separately
on each axis. The original two-row obstacle is reduced
to (4). A signed rotation of occupied and blank records
removes the first-order error from every adjacent generator
simultaneously in §9.

| Section | Main use |
|---|---|
| [§4](#4-what-survives-when-the-two-tails-grow-independently) | Separate the two large rows without transforming the lower permutation |
| [§6](#6-repair-for-unequal-tails-by-a-triangular-map) | Fix the sign on every channel |
| [§8](#8-a-larger-range-from-squared-errors-of-single-exchanges) | Convert local errors to a scalar bound on each whole representation |
| [§9](#9-cancel-the-first-order-error-on-every-pair-at-once) | Obtain the $4/5$ range by a physical rotation |
| [§10](#10-one-circuit-across-the-ranges) | Combine this circuit with the reservoir |
| [§12](#12-the-smallest-failure-of-a-common-correction-angle) | Compute the next obstruction and solve its first example |

**First consider $r=r'=l$.**
Here $\eta=\zeta=\rho$ by inclusion. The common lower diagram
can have arbitrary shape, and neither it nor its two carrier
indices have to be read. Even $h,l$ can grow as
$k/\log^2 k$. The input is allowed to be a coherent
superposition of these sectors. The construction also gives
a reduction for $r,r'>l$ in §4.

## 1. Reading separated steps in parallel

On a physical permutation of $N=2k$ letters, in any specified
order of the slots on one axis, let $J_i=\sum_{j<i}(j,i)$.
For a smooth function $f$ with a flat zero and a flat one
separated by a constant margin, we can compute simultaneously
the bits $f(J_i/N)$ for all positions where these values are
promised to be binary. The circuit costs $\widetilde O(N)$.

Indeed take one fresh bit at each such site, initialized
in the plus state. Select
$$
              \exp\left(i\pi\sum_i x_i f(J_i/N)\right)          \tag{1}
$$
on the local computational bits $x_i$ and apply Hadamards.
The JM elements commute, so this records the entire bit
string without measuring the path. To implement (1) use
[the sample lemma](merge-reservoir.md#2-a-sampling-rule-for-smooth-expressions-in-averages)
on the expression
$$
       i\pi\sum_i z_i x_i f\left(\sum_{j<i} z_j (j,i)\right).
$$
The controls are local bits of the records and are left fixed
by the transpositions of data slots. Smooth Gevrey cutoffs,
one functional level and norm at most $\pi$ meet all the
hypotheses. The empirical operators need not commute. Use
inverse permutation storage to interchange the two axes.
This gives a projector by computing, testing and reversing
on a separated spectrum. For arbitrary inputs a reversible
test can have a nonprojective transition region.

## 2. Put the two large rows on a separate permutation

After the two partial resets and incoming decoder, retain
their two masks. The data are $h$ and a physical permutation
on $l$ letters, because the tail matching is full. Write
$$
       A=k+h,\quad B=(A,b),\quad T=(A,b,\rho),\quad a=k-l .
$$
On each side call the symmetric marked run $X$ of length
$a$, the ordinary run $P$ of length $k$ and the active run
$Y$ of length $l$. Work in the order $X,P,Y$.
Prepare a permutation of $N-l$ with Fourier type $B$ on
the two identical positive $X,P$ lines. This is the
[two-row inverse transform](../growth/hook-recursion.md) and
the second run is a positive horizontal strip. Place the
given permutation on $Y$ as a disjoint block.

Project to the event that **all last $l$ boxes are below
the second row**. It is a single use of §1. The prefix at
$N-l$ is exactly $B$, so a step in the first two rows
has content at least $b-1$ and a lower step has content
at most $l$. For instance use the low indicator equal to
one through $N/8$ and zero from $N/3$ on the original
content scale for sufficiently small $c$. The projector
acts on one axis only. On the other axis both the prefix
and tail subgroup types are preserved.

The restriction with all steps low is the straight diagram
$\rho$ shifted down two rows. It retains the exact Young
action of $S_l$. In particular the only total type there
is $T$, with multiplicity one for $[B]\boxtimes[\rho]$.
To check the scalar, a normalized matrix coefficient on
$S_{N-l}\times S_l$ extended by zero and paired with the
corresponding coefficient on $S_N$ gives by orthogonality
$$
    d=\sqrt{\frac{f^T}{\binom Nl f^B f^\rho}},\qquad
    d^{-2}=\prod_{j=1}^{\rho_1}
        \left(1+\frac{\rho'_j}{A-j+2}\right)
        \left(1+\frac{\rho'_j}{b-j+1}\right).                  \tag{2}
$$
The second identity just counts the changed hooks in the two
old rows. In particular $d^{-2}\le\exp(2l/(b-l+1))$.
This is a constant even if the difference of the two
macroscopic row lengths is small. Projecting after inserting
one long row alone would pay for the interaction between
the two long rows.

The resulting carrier on each side has the required marked
type. On restricting $T$ past the symmetric $P$ strip, the
marked tail must contain $\rho$ by horizontal interlacing.
The symmetric $X$ run forces marked width at least $a$,
so at most $l$ boxes are below that row. Equality forces
$(a,\rho)$. Thus the carrier map is the desired one by
multiplicity one, up to a real sign. The two sides use the
same embedding and the two signs cancel. This argument
works on every pair of indices. The remaining scalar in
(2) is positive.

## 3. Erasing the labels

The number $l$ is already known from either saved mask.
The value of $h$ is recovered from $B$ on $X,P$. To read
it on physical permutations, sort out the images of the
first $N-l$ slots, use the two-row transform on their
standardized permutation, copy $B_1-k$ and reverse.
Equivalently one can use the binary word transform on
the two symmetric runs. The prefix type is unchanged by
the projection. This clears $h$ on every success branch
without keeping a copy. Undo the fixed relabeling of the
runs, then the two partial resets and the parity twist.

On the direct sum of the data registers $h$ and the tail
permutation, the success block before reversing the resets
has orthogonal images for distinct $h$ or $\rho$ by their
distinct total types. It is the desired isometry times
the diagonal (2). Restrict to legal counts by a public
input test. A constant-threshold polar thus gives the
isometry at arbitrary clean error, with polylogarithmic
overhead. One can do this before attaching the inverse
resets. The total cost including the incoming decoder
is $\widetilde O(k)$.

## 4. What survives when the two tails grow independently?

There is a stronger way to use the same construction. Keep
the common $\rho$ of size $l$, but put $m=r-l$ and
$m'=r'-l$ with no equality requirement. On the first
side $X,P,Y$ have sizes $k-r,k,r$. In the $T$ carrier
the $X,P$ prefix has at most two rows by Pieri, and its
second row has length at least $b-r$. The $Y$ steps
therefore split into $l$ low and $m$ high steps with a
gap $\Omega(k)$. This holds for **every** vector invariant
under $X,P$ separately in that carrier. It holds also on
the other axis with its own counts.

There is a quasilinear isometry to the following data on the
two sides together.

* Each side has a binary mask on its $Y$ run naming the low
  positions. Keep the two-row tableau on the high positions
  after $X,P$ and the two-row prefix shape. The $X,P$ line
  is fixed by that shape.
* Keep the two low indices as **one physical permutation**
  of $l$ letters, in Fourier type $\rho$. Its type and
  tableau indices stay implicit. The common two-row endpoint
  $B$ determines $h$.

Here is the proof. Copy both masks by (1). On one side
apply the physical permutation stably sorting its $Y$
letters to high first, low last. Project onto that sorted
pattern. For a fixed input pattern use the reduced adjacent
word for the stable sort, of length equal to its inversion
number. Each swap can reduce that number by at most one.
Thus all successful paths take the off-diagonal branch
at **every** crossing, and all these branches are legal
since the contents are separated. The two subsequences
are unchanged. The scalar is exactly
$$
            \prod_{\text{crossed }i,j}
                    \sqrt{1-(c_i-c_j)^{-2}} .                  \tag{3}
$$
It is positive and at least $\exp(-O(lm/k^2))$. The actual
circuit uses the entire physical permutation by routing
once, without compiling the adjacent word. Retaining the
input pattern makes this a diagonal attenuation of an
isometry on the promised space. The same argument applies
in reverse with a supplied pattern. A polar with constant
threshold removes (3). No matrix element outside the
separated range is needed in this argument. More precisely,
one can implement the direction **from** sorted coordinates
using a test of the requested pattern after routing. The
initial and final path projectors are exact on the whole
fixed-$T$, symmetric-$X,P$ space and the routing preserves
it. For each supplied pattern the sorted domain is a
reducing subspace for the squared block, so the polar on
that domain is valid even with arbitrary extensions outside.
After unsorting, (1) clears the pattern. Use the adjoint for
the opposite direction.

In the sorted basis both axes have common prefix $B$ and
the remaining shape is straight $\rho$ shifted down by two.
Use (2) with **any** two supplied $B$ indices instead of
the identical lines. The same orthogonality argument gives
the same positive scalar, since the identification by
appending a shifted tableau is the same on the two axes.
The two-row transforms consume all the high indices.
When the masks are supplied, their sizes give $l$. When
decoding a physical permutation they are computed first.
This proves the isometry. In particular neither the
two-row spin transform nor the joint placement of a
large arbitrary lower permutation is the missing operation.

## 5. An explicit remaining map on one side

Use the [positive strip realization of the signed gate](merge-subsets.md#1-local-balanced-gates-with-the-prescribed-signs).

Let $i$ be an index of $\eta\vdash r$, used only for the
description. Starting with the standard marked index whose
first $k-r$ steps are in row one and whose remaining path
is $i$ shifted down by one, append the positive $k$-strip
to $T$. Express the result in order $X,P,Y$ by the
permutation moving $P$ before $Y$. Separate the low and
high subsequences as in §4. Call this array $D(i)$.
It is indexed by a choice of $l$ low positions, a
two-row prefix and high path, and a lower tableau of
shape $\rho$. The physical [incoming construction](merge-peel-wide.md#8-low-holes-to-a-physical-tail-matching)
instead gives the array $J(i)$ of the usual induction
of $\rho$ by $m$ symmetric holes to $\eta$. Its indices
are an $l$-subset of $Y$ and a tableau of $\rho$.
Thus the remaining task on each side is the isometry
$$
                            J(i)\longmapsto D(i).              \tag{4}
$$
It must work with the two lower tableaux still paired as
a physical permutation and with coherent $h,l$. The
apparent individual signs matter if the two sides differ.
One can also solve the two sides jointly. For $m=m'=0$
the paired equation is precisely §§2–3. For general
$m,m'$ the incoming and outgoing isometries reduce the
remaining physical problem to the paired version of (4)
in both directions on their images.

A tempting shortcut is to use a mask unchanged and tensor
a fixed binary spin vector onto it. This ignores the
diagonal entry $1/(c_{\rm high}-c_{\rm low})$ of a mixed
Young exchange. Even one high and one low step give a
counterexample on the symmetric two-letter line. If the
high and low contents are $v>u$ and both orders are legal,
the exact probabilities on low-high and high-low are
$(1+1/(v-u))/2$ and $(1-1/(v-u))/2$. Ordinary induction
gives equal probabilities. The loss in the deterministic
sort (3) is quadratic in the inverse distance, but here
the required change of amplitudes is **first order**.
The sort cannot replace that change of basis.


## 6. Repair for unequal tails by a triangular map

In fact (4) can be implemented in the paired coordinates when
$$
                    l\max(m,m')\le c_0 k                         \tag{5}
$$
for an absolute sufficiently small $c_0$. This permits
arbitrary shapes of the two larger tails. It also allows
large $l$ with few surplus boxes, or a small common part
with both surplus counts large. The proof uses the *exact*
sorted component of (4), including its sign.

On one side fix $T$ and look at the $X,P$ invariant space.
Use the separated coordinates of §4. The space of sorted
components is $\mathcal H\otimes[\rho]$ where $\mathcal H$
is the $X,P$ invariant space on the two-row shape $B$,
with $m$ extra positions. There is an easy unit vector
$e\in\mathcal H$. Use the two-row path
$$
        (a)\longrightarrow(a,m)\longrightarrow B,\qquad
                      a=k-r ,
$$
with the $m$ extra letters first after $X$, then a positive
$P$ strip. Reorder physically to $X,P,$ extras. This is a
two-row calculation, including the reordering, by the
two-row Fourier circuit and physical permutations. For
example use an arbitrary second index on $B$ to implement
the reordering and then clear that index. The $m$ letters
in $e$ are symmetric.

Write $E$ for the inclusion of sorted coordinates into the
carrier, and let $R$ be the actual action of $S_r$ on the
last $r$ places. For each pattern $C$ of $m$ high and $l$
low positions let $g_C$ be the stable shuffle from sorted
order. Define a square operator and a simple isometry by
$$
  L_0 |C,v\rangle = R(g_C) E v,\qquad
  F|C,q\rangle=|C,e,q\rangle .
$$
Use separated coordinates for the output of $L_0$ as well.
The action on the domain of $L_0$ is ordinary induction
from the two sorted runs. In particular $F$ intertwines
the usual induction of the trivial $m$-run and $[\rho]$
into that domain.

**Exact identity.** With $J,D$ from §5 there is a scalar
$s_\eta>0$ such that
$$
                     L_0^\dagger D=(-1)^l s_\eta FJ .           \tag{6}
$$
It suffices to check the sorted component by equivariance.
Move the $P$ strip in the defining index of $D$ past the
last $l$ active letters but leave the first $m$ before it.
For a sorted component the first $N-l$ positions have shape
$B$. Thus the first $m$ active boxes were all in row two
because the marked prefix has width exactly $a$. They had
to be the first row of $\eta$. Moving $P$ past those $m$
as well now gives exactly $e$. The low index is carried
by the last $l$ letters. This proves that the sorted
component takes values in $e\otimes[\rho]$. Since it
intertwines $S_m\times S_l$, Pieri multiplicity one makes
it proportional to the sorted component of $FJ$.

To fix the sign, take any nonzero sorted coefficient of
$J$. Its normalization is positive. In the defining
carrier of $\eta$ the coefficient moves a positive
$m$-strip from after the $\rho$ tableau to before it.
Compute this from the last old box backwards by the
[one-box exchange](../induction/batched-induction.md#proof-of-the-local-rule).
At a step let the content on the $\rho$ path be $x$ and
the corresponding content on the $\eta$ path be $y$.
The exchange has sign $\operatorname{sgn}(y-x)$ if they
differ and positive sign in the forced equal-box case.
For $D$, moving the $P$ strip through the same sequence
uses old content $y-1$ and new content $x-2$. Hence its
sign is $\operatorname{sgn}(x-y-1)$ with the same positive
convention at equality. For integral $x-y$ these signs
are always opposite. There is no extra sum here. Specifying
the input and output paths fixes both shapes at every
one-box exchange. The smaller strips are valid for $D$
whenever they are valid for $J$, since the intermediate
shapes are $(a,\eta_*)$ and $(A,b,\rho_*)$ and the
remaining horizontal condition is exactly
$\eta_*/\rho_*$ horizontal, with $a\ge b\ge\eta_1$.
Each legal exchange coefficient is nonzero by the positive
first and last strip weights or the forced crossing
formula. The case $m=0$ uses the identity exchanges for
$J$. This proves (6), with a sign independent of $\eta$
and $m$. It cancels across the two axes.

**A bound independent of the number of patterns.** Put
$g=b-r-l-2=\Omega(k)$, a conservative lower bound on
the content separation. Then in the separated coordinates
$$
       \|L_0-I\|\le \frac{lm}{g^2}+
                            \sum_{d\ge1}(lm/g)^d               \tag{7}
$$
when $lm<g$. Expand the reduced stable shuffle for each
input pattern into paths of patterns. Equal-color
exchanges use the whole orthogonal matrix on the internal
paths. A mixed exchange takes the off-diagonal branch
unless it **skips** the exchange, in which case it has
norm at most $1/g$. With no skips we have (3), differing
from one by at most $lm/g^2$. With $d$ skips each block
contribution has norm at most $g^{-d}$. Each column has
at most $(lm)^d$ such contributions since the word length
is at most $lm$.

Here is why the **same count holds per row**. Draw the
ideal wires of the stable shuffle, labeling them by
their final positions. The actual colors follow these
wires except at a skip, which interchanges the colors on
the two wires. Record their two final names for each
skip. Starting at the output pattern and undoing these
color changes in reverse order, each change chooses a
pair of opposite colors, with $lm$ choices. After undoing
all of them the colors in final names are exactly the
requested pattern $C$. This determines the entire ideal
shuffle word. Two distinct ideal wires cross at most once,
so the recorded pairs also determine *where* in the word
the skips occurred. Any invalid record can be discarded.
Thus the block row and column sums of norms obey the same
bound, proving (7) by the Schur test. Counting only
per-column error could have lost an exponential factor.

By (6), $|s_\eta-1|\le\|L_0-I\|$ and
$$
                   \|D-(-1)^l FJ\|\le2\|L_0-I\| .              \tag{8}
$$
These are operator estimates on the whole input of a
given type. The same estimate holds on the direct sum
of types since both collections $D$ and $FJ$ are
isometries on orthogonal sectors, and (6) uses the same
$L_0$ for all of them.

## 7. Removing the entire remaining error at once

Use a public test of $0\le m,m'\le h$ and (5), available
from the rank and sizes of the tail matching and the saved
$h$. Keep the two display masks from the incoming decoder.
The following block takes the tail matching to the physical
output between resets.

1. Use $F$ on both sides. The two low subsets already
   exist in the tail matching, and the two indices of
   $\rho$ are kept as its physical permutation. Prepare
   the two $e$ indices with their respective $m,m'$.
   Apply §4 in the unsorting direction. The value of $h$
   is consumed in the two-row label $B$ and $l$ is
   available from the low patterns until they are cleared.
2. Project to minimal marked width $k-r$ on the first
   side and $k-r'$ on the second. In $X,Y,P$ order this
   tests that all $Y$ steps avoid the first row. Use (1)
   since the two ranges for those contents are separated
   by $k-2r-O(1)$ or $k-2r'-O(1)$. The symmetry of $X$
   and $P$ is preserved. These projections keep the desired
   vector exactly.
3. Average the block over both active groups. Apply a
   uniform permutation of the $r$ names and one of the
   $r'$ names at input, then undo them on the two output
   $Y$ runs. Unprepare both keys, retaining their clean
   corner. This costs $\widetilde O(k)$.

The ideal block is real. It has the correct total type
$T$ even before the projection since §4 was performed in
that carrier. Distinct $(h,l,\rho)$ give distinct $T$.
For fixed $T$ the projected space, as a representation
of the active groups, contains each allowed pair of
types exactly once. Indeed the marked shapes must be
$(k-r,\eta),(k-r',\zeta)$ by the width tests and the
straight lower subdiagrams, and adding the ordinary
strips is multiplicity free. Hence the averaged block
is a real scalar times the desired map on each input
summand. The two signs from (8) cancel. For sufficiently
small $c_0$ the unaveraged error on the whole promised
domain was at most $1/4$ by (7)–(8) and the two-factor
triangle inequality. Projection and averaging cannot
increase that error. The scalar is in $[3/4,1]$.
The constant-threshold polar therefore gives the exact
desired orientation up to the requested numerical error.
The polar is applied to the block on the tail data before
undoing the resets. At fixed display masks all the legal
tail matching sectors are included, and a public count
test annihilates the others. This avoids any assumption
on unitaries extended away from their promised inputs.

This gives a proposed $\widetilde O(k)$ cost under (5)
including both resets and the incoming decoder. The
conclusion uses the separated-step and shared-partition
constructions above. The shuffle matrix $L_0$ serves
only in the proof. We never implement its exponential
sum of columns.

The remaining gap includes $k=s^8$, $h=2s^6$,
$\rho=(s^3)^{s^3}$ and $\eta=\zeta=(s^6,\rho)$.
Here $l=m=m'=s^6$, $\eta/\rho$ is horizontal, and
$b=k-3s^6$. All the interlacings hold for large $s$,
but $lm/k=s^4$. The stable sort still has good
normalization on this example. It is the correction
in (6)–(8) whose cost is uncontrolled.

The [finite calculations](../../../experiments/merge_exit.py)
and [tests](../../../tests/test_merge_exit.py) use ordinary
Young matrices for the crossing products, the signed sorted
component and the difference from an uncorrected mask. They
check the hook ratio independently by dimensions. The
finite checks do not compile the asymptotic circuits.


## 8. A larger range from squared errors of single exchanges

The very same circuit with a wider count test works if
$$
       l\,m(l+m)\le c_1 k^2,\qquad
       l\,m'(l+m')\le c_1 k^2                                \tag{9}
$$
for a sufficiently small absolute $c_1$. Keep the initial
small-hole and near-full-width hypotheses. This reaches
**all three counts of order $k^{2/3}$ together** with
small enough constants. In particular no upper bound on
the Durfee size of the common tail is required. The
operator estimate (8) can be replaced by a mean-square
estimate because the circuit already averages over the
two active groups. A separate argument is needed to fix
the sign.

### The two tests on a single axis

Keep the full $X,P$ invariant space of $T$ in separated
coordinates. In addition to $R$ of §6 use the ideal
induced representation $R_0$. On adjacent mixed letters
it uses a literal flip. On equal colors it uses their
ordinary Young action, which is exactly the corresponding
block of $R$. Indeed the low boxes have a common content
shift, and interleaving low letters leaves all high
contents unchanged. Define $Z=FJ$ on $[\eta]$ and write
$V$ for the action of $S_r$ there. Thus $R_0(u)Z=ZV(u)$.
Write $\|W\|_*^2=\operatorname{Tr}(W^\dagger W)/f^\eta$.
This is a Hilbert space norm on maps, with $\|Z\|_*=1$.

Let $\mathcal T$ average $W\mapsto R(u)W V(u)^\dagger$
over $S_r$. Let $P_i$ symmetrize $X$ together with the
$i$th active letter, acting within the invariant space.
Let $Q$ project onto minimal marked width $a=k-r$.
The two orthogonal projections $\mathcal T$ and $W\mapsto QW$
commute. Their common range on these maps is the line
of $D$ by multiplicity one. Two exact facts are
$$
              P_1 Z=0,\qquad
              I-Q\ \le\ 2\sum_{i=1}^r P_i .                   \tag{10}
$$
For the first, a low first letter creates a third row.
Symmetrizing $X$ with it would permit at most two rows
along with $P$. For a high first letter, the corresponding
projector acts on $X,P$ and the first high step exactly
as on the two-row index $e$. The later low positions do
not change this prefix operation. In $e$ the first
extra letter is in row two when placed immediately after
$X$. This proves the first identity for every pattern.

For the second, on the symmetric $X$ space
$(a+1)P_i=1+\sum_{x\in X}(x,i)$. On a marked type
$(a+d,\omega)$ and active type $\tau$, the eigenvalue
of $(a+1)\sum_i P_i$ is
$$
     r+c_{(a+d,\omega)}-\binom a2-c_\tau
       =d(a+1)+\binom d2+c_\omega-c_\tau ,
$$
where $c$ denotes total content. By Pieri, $\omega\subseteq\tau$
with $d$ more boxes in $\tau$. Thus this vanishes at $d=0$
and is at least $d(a+1-r)$ otherwise. This proves (10).

### Accumulating squared costs

For $r\ge2$ an adjacent generator $s_i$ satisfies
$$
 \|(R(s_i)-R_0(s_i))Z\|_*
     \le \frac2g\sqrt{\frac{2lm}{r(r-1)}} =: u_0 .              \tag{11}
$$
Indeed the difference is supported on unlike neighbors
and the two-by-two Young block differs from a flip by
at most $2/g$. The normalized trace of $ZZ^\dagger$
on patterns is uniform by $R_0$ invariance and transitivity.
Telescoping a word of length $t$ gives $t u_0$ on $Z$,
since any ideal suffix acts there by a right unitary.
Bringing letter $i$ to the front takes at most $r$
swaps. Applying (10) and using $P_1 R_0(u) Z=0$ gives
$$
                  \|(I-Q)Z\|_*^2\le 2r^3 u_0^2 .               \tag{12}
$$

A transposition takes at most $2r$ adjacent factors.
In any unitary $S_r$ representation the sum of identity
minus transposition over all pairs is at least $r$
times the projection away from invariant vectors. This
follows from the transposition content eigenvalue, largest
outside the trivial type at $(r-1,1)$, by moving boxes up
the diagram. Apply this to the action on maps defining
$\mathcal T$. Since each transposition is an involution,
$$
  \|(I-\mathcal T) Z\|_*^2
    \le\frac{1}{2r}\sum_{i<j}
          \|R((i,j))Z-ZV((i,j))\|_*^2
    \le r^3 u_0^2 .                                             \tag{13}
$$
The cases $r\le1$ are exact. Together, for the real scalar
$t_\eta=\operatorname{Tr}(D^\dagger Z)/f^\eta$, we obtain
$$
             1-t_\eta^2\le 3r^3u_0^2
                            \le 48\,lmr/g^2 .                  \tag{14}
$$
Thus the scalar stays bounded away from zero in (9).
The quadratic error saving depends on symmetry of the
trace on **each fixed type**. After averaging, the result
is a scalar on that entire type, so the final guarantee
is in operator norm, including on superpositions.

### Why the sign cannot change

Hold $h,l,m,\rho,\eta$ fixed and increase $k$ continuously
to infinity in these small carrier matrices. We detail
the continuation because a lower bound only at integer
points would not settle the sign. In the $X,P,Y$ order,
name the first two row lengths after the first two runs
by their offsets from $k$. Keep the $r$ subsequent row
choices explicitly. All the possible names are fixed
once $k$ is sufficiently large compared to $r+h+1$.
Young mixed distances vary affinely with $k$, and the
equal-color distances are constant. The same holds
for the two-row calculation with $m$ extras.

Both $D$ and $e$ have real analytic algebraic entries
on this ray. To see this without moving through $k$
adjacent generators, exchange the symmetric $P$ strip
past one active letter at a time, starting with the last.
At each intermediate stage the active prefix before $P$
has bounded length after $X$, and the shape after $P$
is within $r$ boxes of $T$ or $B$. Use a single normalized
positive strip index there. The one-box rule of §6 uses
products of factors $1\pm1/(z-c)$ over the strip and in
the forced case $1-1/(z-c)^2$. In each row these telescope
to ratios at the two endpoints, since the contents are
consecutive. Endpoints are affine in $k$. Forced equalities
and canceled endpoints are fixed by the offset names.
All admissibility and sign comparisons are constant on
the ray, since a growing difference has magnitude
$k-O(r+h+1)$. Thus the formulas use only arithmetic
and positive square roots of rational functions, with
no zeros of any nonzero radicand on the ray. This argument
also gives $P_1$ by moving only the first active letter
before $P$, testing for a top-row step and reversing.
Conjugate by $R$ for the other $P_i$.

All matrix identities used in (10)–(14) persist. In
detail, a real analytic algebraic function on this ray
vanishing at all large integers is identically zero,
by the nonzero constant coefficient of a minimal
polynomial for a nonzero function. This applies to
orthogonality, equivariance and $P_1Z=0$. For the gap,
the sum $\sum P_i$ is annihilated by the product of the
linear factors given by the eigenvalues in (10), with
the same finite list of $d,\omega,\tau$ and zero.
All nonzero roots stay at least $1/2$. The kernel projector
$Q$ is the product of $I-(\sum P_i)/v$ over nonzero
roots $v$. It is therefore algebraic as well. The identity
that $Q\mathcal T$ is the rank-one projection onto $D$
extends by the same argument. This proves (14) for all
real values along the ray. As $k$ increases its right
side only decreases. At sufficiently large integer $k$,
(8) fixes the sign to $(-1)^l$. By continuity this sign
holds at the starting value.

On two axes the scalar after §7 is the product of the two
$t$ values, since the averages are independent. It is
positive and bounded below by a constant. The same polar
therefore proves (9). For the example at the end of §7
the quantity $lm(l+m)/k^2$ still grows as $2s^2$.


## 9. Cancel the first-order error on every pair at once

Here is a further gain with a physical circuit. Keep
$r=l+m$, $r'=l+m'$, $h,r,r'\le c k\log L/L$. A sufficient
condition on each side, with $r$ replaced by $r'$ for
the second, is
$$
                r^3(h+r+1)^2\le c_2 k^4 .                     \tag{15}
$$
In particular $h,r,r'$ can all reach a small constant
times $k^{4/5}$. The choice between (9) and (15) can be
made separately on each side, since both use the same
output projection and averaging. Only public counts of
the tail matching are needed at this point.

Let $n_i$ indicate that active position $i$ is low, and
write $S_{ij}=R_0((i,j))$. On the ideal induction space
use the skew generator
$$
                  K=\frac1{2k}\sum_{i<j}(n_i-n_j) S_{ij}.
                                                                    \tag{16}
$$
It is skew since the transposition exchanges the indicators.
It preserves the full range of $F$, including arbitrary
mask amplitudes and lower indices, because the high vector
$e$ is symmetric on its $m$ extras. In particular
$P_1 e^K Z=0$ by the first part of (10), which holds
on that entire range. There is no assumption that $K$
itself has small norm.

For adjacent $S=S_{i,i+1}$ put $H=n_i-n_{i+1}$. Conjugation
by $S$ permutes the summands of (16) except for the
single reversed pair. Thus the following commutator
is exact.
$$
                [K,S]=H/k .
$$
Only terms touching $i$ or $i+1$ contribute to $[K,H]$.
Consequently $\|[K,H]\|\le 2r/k$ and the unitary integral
remainder yields
$$
         \|e^K S e^{-K}-S-H/k\|\le r/k^2 .                      \tag{17}
$$
In the true Young action on mixed neighbors the diagonal
is $H/(c_{\rm high}-c_{\rm low})$. Every high content is
$k+O(h+r+1)$, every low content is $O(r+1)$ and their
distance is at least $g=\Omega(k)$. The change of the
off-diagonal from one is $O(1/k^2)$. On equal colors
$R(s_i)=S$ exactly. Thus
$$
          \|R(s_i)e^K-e^K R_0(s_i)\|
                        \le C(h+r+1)/k^2 .                     \tag{18}
$$
The coefficient $1/2$ and the orientation of (16) both
matter. No Trotter approximation over the pairs was used
in this estimate.

Replace $Z$ by $Z_1=e^K Z$ in §§7–8. It is still an
isometry. Use (18) for the one-exchange error and telescope
directly against $Z_1 V(u)$. The width and invariant
projection estimates give
$$
       1-\left(\operatorname{Tr}(D^\dagger Z_1)/f^\eta\right)^2
                 \le 3 C^2 r^3(h+r+1)^2/k^4 .                 \tag{19}
$$
This is sufficient at (15). The sign argument is unchanged.
The projection identities extend as before, and $e^K$
is continuous on the ray and tends to identity with
$h,r,l$ fixed. Its entries need not be algebraic because
(17)–(19) hold directly at every real point of the ray.
At large $k$ equation (8) again fixes the sign.

**Physical implementation.** Before attaching $e$, the low
positions on a given side of the tail matching are the
occupied slots. Store a target value or blank in each source
slot. Then $(n_i-n_j)S_{ij}$ acts by a signed swap of a
value and a blank, vanishing on the other two occupancy
patterns. This is a local skew contraction with coefficient
$1/(2k)$. Its evolution for unit time costs
$\widetilde O(k)$ by [shared partition](../reductions/shared-partition.md),
padding with zero interactions to $k$ sites. Reorient the
matching by sorting for the other axis and apply its
chosen correction. The two actions commute since the
marked permutations and occupation tests on opposite
sides commute. Then continue with the two binary indices
and the physical output of §7. Apply the averages of §7
to the **entire** corrected circuit, including these
rotations. This proves the claimed cost subject to the
same circuit primitives.

The preceding $s^8$ example is now covered by (15).
An example still outside these estimates takes
$k=s^{10}$, $l=m=m'=s^9$, $h=2s^9$,
$\rho=(s^5)^{s^4}$, $\eta=\zeta=(s^9,\rho)$.
The common diagram has $s^9$ boxes and unbounded Durfee
size. Its two horizontal extensions have $s^9$ surplus
boxes each. For large $s$ all diagrams fit and
$r^3(h+r+1)^2/k^4$ grows as $\Theta(s^5)$. Thus (19)
does not prove unrestricted quasilinear cost.


## 10. One circuit across the ranges

Let $\Delta=\lceil\delta k\rceil$, for instance with
$\delta=c_3/(2+\log(k+2))^2$ for small fixed $c_3$.
Take $k$ above a fixed threshold, using a polynomial
circuit at bounded sizes. Use the following promises on
the **input**.

* If $\max(h,r,r')\ge\Delta$, use the
  [short final interval](merge-cone.md). In this branch
  $r,r'$ just mean the two marked first-row defects.
* Otherwise all counts are in range of the
  [incoming decoder](merge-peel-wide.md#8-low-holes-to-a-physical-tail-matching).
  Use (9) or (15) on each side. In this branch the only
  promise needed is that at least one of these two bounds
  holds per side. In particular the bounds hold whenever
  $\max(h,r,r')\le c_4 k^{4/5}$ for small enough $c_4$.
* One may include the [few-hole circuit](merge-subsets.md)
  on $h\le(\log(k+2))^{C_4}$, with $C_4$ fixed, using
  this branch first.

The span of these input promises admits a single proposed
quasilinear circuit, with no promise flag or output
truncation. Here is a way to distinguish the first branch
without a prior promise. On either marked permutation
action, use a smooth nondecreasing function $f$ equal to
zero up to $0.6$ and one from $0.7$. The scalar
$$
                   \sum_{i=1}^k f(J_i/k)
$$
on a type of width $w$ equals
$u(w)=\sum_{j=0}^{w-1}f(j/k)$ because no other row can
reach those contents. For the threshold $w=k-\Delta$
the next value differs by exactly one. Use controlled
evolution for (1) without local bits and phase estimation
on a period larger than $2k$. Accuracy $1/4$ needs only
constant maximum evolution time and $O(\log k)$ phase
bits. Use coherent median repetition to make the wrong
side amplitude arbitrarily small and reverse the tests.
The threshold sum itself may be computed by a linear
scan. The two marked actions are physical slot actions
in permutation or inverse permutation storage. Use the
ordinary orbit conversions if starting in matching
coordinates. These tests and the direct count $h$ commute.
The choice between (9) and (15) uses $l$ after the
incoming decoder, uncomputing any controls before the
unsorting circuit consumes the masks.

In particular, make a block for each disjoint input
branch by first testing it in the clean corner, then
running its circuit. Sum the constant number of blocks
by a uniform selector. The ideal promised images are
orthogonal since the branches implement restrictions
of the same signed unitary. To avoid any assumption on
outputs of unpromised inputs, include the count tests
(9) and (15) **as a union** on the second branch in
the incoming coordinates, so the ideal block is zero
on the remaining inputs. These counts label channels
of the decoder and are reversible before making the
output. The outer block is a positive constant times
the desired partial isometry. A constant-threshold polar
restores unit normalization with no branch information
retained. The same argument accommodates operator errors
by reducing their budgets before the polar. This is why
a coherent input test suffices even though the output
hole number need not equal its input value.

## 11. Numerical checks on the collective correction

On $k=8$, $h=2$, $\rho=(2)$, $\eta=(3,1)$, the per-axis
normalized real trace overlap with the true outgoing Young
matrix changes from $0.969949$ to $0.985404$ after (16).
For $k=7$, $h=1$, $\rho=(2,1)$, $\eta=(3,1)$ its magnitude
changes from $0.944696$ to $0.964366$. The latter scalar
is negative as predicted by $(-1)^l$. The
[checks](../../../tests/test_merge_exit.py) include all
adjacent commutators, the unitary integral remainder and
eleven finite overlap comparisons. A monotone improvement
at every size is not needed by (19).

One should not extrapolate the separated basis to every
small $k$. At $k=7,h=2,\rho=(2),\eta=(2,2)$ one has
$b-m=1<\rho_1=2$. Some shuffles of the two subsequences
are illegal tableaux. The direct mask embedding then
fails to be an isometry. The large-$k$ hypotheses above
exclude this, and the reference checks this condition.
The numerical comparisons concern component matrices.
They give no practical gate-count estimate for the
recursive simulation.


## 12. The smallest failure of a common correction angle

Take $l=m=1$, $\rho=(1)$, $\eta=(2)$,
$1\le h\le k/4$, with $k$ large. The high step can be
the last box of **either** row of $B=(k+h,k-h-1)$.
Both alternatives have nonvanishing weight even as $k$
grows. On $e$ the probability of the first is
$$
       w_+=\frac{(k-h-1)(h+2)}{(k-1)(2h+2)},\qquad
       w_-=1-w_+ .                                             \tag{20}
$$
Indeed let $a=k-2$, $A=k+h$, $b=k-h-1$. Move the
positive $P$ strip past the extra step of content $-1$.
For final content $A-1$ the squared one-box exchange is
$$
 \frac1{A^2}
 \prod_{d\in [a,A-2]\,\cup\,[0,b-2]}
              (1+1/(d+1))(1+1/(A-1-d))
       =\frac{b(A-a)}{(a+1)(A-b+1)} .
$$
This is (20). The low content is $-2$. The two gaps are
$d_+=k+h+1$ and $d_-=k-h-1$.

In order low-high, high-low, write $u_d$ for the positive
unit eigenvector with components
$\sqrt{(1+1/d)/2},\sqrt{(1-1/d)/2}$ of the corresponding
mixed exchange. On this symmetric input the uncorrected
mask is uniform. Any correction producing a single common
unit mask vector $v$ independent of the high path leaves
adjacent-intertwining defect squared
$$
    \sum_{\pm}w_\pm\|(R_{d_\pm}-I)v\|^2
       \ \ge\ 4w_+w_- \sin^2(\angle(u_{d_+},u_{d_-})).          \tag{21}
$$
Indeed the average of the two rank-one projections onto
the $u$ vectors has trace one and determinant equal to
the right side divided by four. Its smaller eigenvalue
is at least the determinant. The angle difference equals
$\tfrac12|\arcsin(1/d_+)-\arcsin(1/d_-)|$. Thus even
optimizing the common vector leaves norm error
$\Omega((h+1)/k^2)$. This matches the order of (18) here.
The example limits the **local estimate for a common
mask rotation**. Its small number of letters makes the
whole instance easy for §8, and it gives no lower bound
for general circuits.

For this example an exchange-dependent rotation through
$\tfrac12\arcsin(1/d)$ toward low-high fixes the mixed
exchange exactly. Applying just this conditional rotation
keeps the old high weights, which in general violates the
first-letter constraint in (10). Equation (6) says that
the high-first amplitudes must be proportional to the
original $e$. Thus first rescale the two high amplitudes
by $(1-1/d_\pm)^{-1/2}$ and normalize, then perform the
two conditional rotations. This solves both constraints,
up to the common sign in (6). The two-row preparation,
controlled rotations and the constant-size change of
amplitudes have quasilinear cost here. With many active
letters the corresponding controls share high and low
indices and their order matters.

More generally a sufficient target for further improvements
is a continuous isometry $Z_*$ from the same active indices
with the same orientation at infinity. Suppose
$\|P_1 Z_*\|_*\le v$ and each adjacent intertwining
error $\|R(s_i)Z_*-Z_* V(s_i)\|_*\le u$. The argument of
(12)–(13) yields
$$
      1-|\operatorname{Tr}(D^\dagger Z_*)/f^\eta|^2
                     \le 2r(v+ru)^2+r^3u^2 .
$$
For real frames, small constant multiples of $r^{-1/2}$
and $r^{-3/2}$ for $v,u$ on the entire ray would suffice.
The [joint transport](merge-joint-transport.md#4-a-single-real-unitary-for-the-rotations-and-amplitudes)
gives an alternative using the group action and width projector directly.
