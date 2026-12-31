# Rectangle pairs at every determinant endpoint

Take the [determinant seed](determinant-seed.md#1-sufficient-target)
on $q$ rows with $\Lambda=\theta+(t^q)$. Write the **padded**
$\theta$ as $k$ constant bands, with values
$w_1>\cdots>w_k\ge0$, heights $h_i$, and $\sum_i h_i=q$.
Keep the band at zero if present. The skew tiles
$Q_i=(t^{h_i})$ can overlap in their **column ranges**. We do
not require equal heights or disjoint column ranges.

Here is a version of the [square Gram calculation](color-polar.md#4-the-two-square-filters)
that works even at overlaps. Project the physical seed onto the
highest vector of its old factor. Its range lies in a product of
determinant sectors. Its output Gram is an ordered product of
positive contractions, one per pair of bands. A pair with
$a=h_i,b=h_j$, $i<j$, has channel and eigenvalue
$$
 \begin{split}
 d&=w_i-w_j+\sum_{i<l<j}h_l,\qquad p=\min(a,b),\\
 \mu&=(t+u_1,\ldots,t+u_p,t^{|a-b|},t-u_p,\ldots,t-u_1),\\
 f_{ij}(\mu)&=\prod_{r=1}^p\prod_{c=1}^{u_r}
                          \frac{d+r-c}{d+a+b-r+c},
 \quad t\ge u_1\ge\cdots\ge u_p\ge0 .                          \tag{1}
 \end{split}
$$
It is zero exactly when $u_1>d$. At the rounded endpoints
$t=2\ell$, $w_i\in\ell\mathbb Z$, **only neighboring bands at
spacing $\ell$ can have zero channels**. The other pairs can still
be poorly conditioned.

Under the collective reset hypothesis all $\binom k2$ pair
readouts, phases or individual filter dilations together fit
$\widetilde O(k^2 K^{3-\delta}+M^{3/2})$ at the seed caps.
This uses one carrier change for the whole sequence.
The unresolved operation is a normalized change of basis.
Dilating the product as a success block does not implement that
change of basis.

The [flag construction](color-flag.md) reconstructs the entire
isometry from (2) with a normalized operation for each band.
Implementing those operations efficiently remains open.

## 1. The physical projection

Write $m=qt$ and $D=[\Lambda/\theta]$. Use the singleton isometry
$T|v\rangle=B_v e_\Lambda$ into
$V_\theta\otimes(\mathbb C^q)^{\otimes m}$ and its
[ordinary permutation convention](determinant-seed.md#3-the-two-singleton-descriptions).
Let $\mathcal D$ be the subspace of the tensor slots transforming by
$\boxtimes_i\det^t$ under the block diagonal group $\prod_i U(h_i)$.
This group is the Levi subgroup of the block decomposition. Its
action preserves the highest line of $V_\theta$ with character
$\boxtimes_i\det^{w_i}$ and that of $V_\Lambda$ with character
$\boxtimes_i\det^{w_i+t}$. Hence the map
$$
             A=(\langle e_\theta|\otimes I)T
$$
lands in $\mathcal D$. Assigning each band its $th_i$ slots, and
applying Schur–Weyl duality within them, identifies
$$
 \mathcal D\simeq
 \operatorname{Ind}_{H}^{S_m}\sigma,\qquad
 H=\prod_i S_{th_i},\qquad \sigma=\boxtimes_i[Q_i].
$$
Use orthonormal coset copies. In each tensor block identify the
projection of the sorted word with $t$ occurrences of each letter
with a **positive** multiple of the unit row-reading tableau.
The projection is nonzero because the sorted word pairs with a
product of alternating columns, and the row-fixed line in $[Q_i]$
is unique.

Let $j:\sigma\to D$ insert the internal tableaux into the bands
in top-to-bottom order. This is an isometry intertwining $H$.
Define $L:\mathcal D\to D$ by $L[g,x]=D(g)jx$, with no
multinomial prefactor. The grouped words generate $D$ by the
[adjacent-swap argument](color-polar.md#1-a-direct-circuit-with-a-singular-value-parameter).
In particular $L$ is surjective even when the rectangles overlap.
Then
$$
                      A=b_0 L^\dagger,\qquad b_0>0 .           \tag{2}
$$

To verify the gauge, test on the sorted tensor word with $t$
copies of each of $1,\ldots,q$. This coordinate of $A$ vanishes
except on the row-reading skew word. To see the support, reverse
the physical column names on the whole seed, including its old
factor. This acts by the longest permutation under $U(q)$.
The highest H index becomes the extremal index with run lengths
$\Lambda_q,\ldots,\Lambda_1$ up to an overall sign. This index
is unique, since permuting the weights carries a highest weight
space to a one-dimensional space. Its chain builds the successive
suffixes of $\Lambda$ from the bottom, inserting a full-width
horizontal strip each time. The old factor has the analogous
extremal index for $\theta$. The tensor slots are singletons,
so the tested word now asks the last H strip to hit precisely
the first $t$ V labels, the preceding strip the next $t$, and so on.

Apply the [full-width pivot](color-tree.md#a-nonzero-pivot-for-every-input-word)
one strip at a time, scanning V slots backwards. A top-row V
deletion forces a hit. Otherwise the unique no-hit choice keeps
the H strip full, emitting the old V step one row higher.
For any skew word the canonical hits of this strip are just
the $t$ labels of its top row. The first deviation can only
introduce an earlier hit in the scan. The tested word puts all
$t$ hits as late as possible at every strip. Thus the input
must be row reading and the pivot is nonzero. Its sign in the
**original** coordinates is positive by the
[highest probe](physical-bell.md#the-phase-of-the-reversed-tensor)
with every V step a singleton. Taking the $H$ orbit of the sorted
word and then all $S_m$ translates proves (2).

## 2. The product formula, including singular overlaps

For $i<j$ define $G_{ij}$ by inducing the two factors together
first, applying a scalar $g_{ij}(\mu)$ on each constituent
$[\mu]$, then extending to the whole induced representation.
Write $c(y)=\operatorname{col}(y)-\operatorname{row}(y)$ in
local straight coordinates and $D_0=d+a$ for the difference
of northwest contents. The scalar is
$$
 g_{ij}(\mu)=
 \frac{\prod_{y\in\mu\setminus Q_j}(D_0+t-a-c(y))}
      {\prod_{x\in Q_i}(D_0+c(x))}.                            \tag{3}
$$
Let $B_{ij}=(t^{a+b})$ and $F_{ij}=G_{ij}/g_{ij}(B_{ij})$.
In any adjacent sorting schedule reversing all band names once,
write the chronological pair list as $p_1,\ldots,p_l$. Then
$$
 L^\dagger L=G_{p_l}\cdots G_{p_1},\qquad
 AA^\dagger=F_{p_l}\cdots F_{p_1},\qquad
 b_0^2=\prod_{i<j}g_{ij}(B_{ij})^{-1}.                         \tag{4}
$$

### Separated rectangles

First suppose all consecutive gaps $w_i-w_{i+1}\ge t$.
The reversing-order proof of
[the square product](color-polar.md#4-the-two-square-filters)
works with unequal block sizes as follows. The opposite ordering
requires $\sum_{i<j}|Q_i||Q_j|$ crossings. Factoring the relative
slot permutation by its within-block subgroup, its stable
representative has at most this many inversions, with equality
only at complete reversal. The all-exchange terms preserve the
internal tableaux and give the scalar overlap
$\prod_{i<j}\prod_{x\in Q_i,y\in Q_j}
\sqrt{1-(D_0+c(x)-c(y))^{-2}}$, using each pair's own $D_0$.
Consequently the two opposite induced maps have mixed Gram
equal to that scalar times identity.

For one pair move the boxes $x$ of $Q_i$ from last to first
past $Q_j$. The singleton exchange uses
$1-\Omega_x/(D_0+c(x))$ on the initial coset, where $\Omega_x$
sums transpositions of slot $x$ with all slots of $Q_j$.
Indeed the block for exchanging the singleton with the first
slot of $Q_j$ is the Young diagonal $-1/(D_0+c(x))$.
Conjugate by the internal group for all other slots. As in
[the adjoint-row calculation](color-polar.md#derivation-from-the-young-generators),
put $J_x$ equal to the star against later labels of $Q_i$
and $X_x=J_x+\Omega_x$. At the seed the eigenvalue of $J_x$
is now $t-a-c(x)$, by turning the $a$ by $t$ rectangle.
In the adjoint row the numerator factors therefore become
$D_0+t-a-X_x$ in increasing label order. $J_x$ commutes
with the already replaced $X_y$ for $y<x$. The $X_x$ are the
ordinary content operators in the order $Q_j$ followed by $Q_i$
in reverse, giving (3). The overlap scalars cancel against the
opposite-order mixed Gram. This proves the first identity of (4)
with the stated order of factors.

### Why continuation is legitimate at a collision

Ordinary seminormal denominators on a *disconnected* word basis
can vanish at the desired integer shifts. Instead use a recurrence
for matrix coefficients of the grouped words. In the actual skew
basis let $Y_b$ be the diagonal content of slot $b$, including
the translation of its box. The adjacent generators obey
$$
 Y_b D(s_i)=D(s_i)Y_{s_i(b)}
                +(\mathbf 1_{b=i+1}-\mathbf 1_{b=i})I .
$$
This is immediate on each Young two-by-two block and also holds
when a swap is forbidden.

Compute $\langle jU,D(g)jV\rangle$ for internal tableaux $U,V$.
Factor $g$ on the right to leave a stable shuffle $p$, absorbing
the within-band action into $V$. These internal matrices do
not depend on the gaps. If $p=1$ the entry is a Kronecker delta.
Otherwise commute $Y_b$ through a reduced word for $p$. This gives
the desired entry multiplied by
$$
                  c_b(jU)-c_{p^{-1}b}(jV)
$$
as a signed sum of entries from shorter permutations. Choose
$b$ as the first position where the shuffled **band labels**
differ from top-to-bottom order. The arriving slot is the very
first box of a later band by stability. It is that band's
northwest box. Its content is strictly smaller than the smallest
content in the band at $b$, even if their columns overlap.
Thus the recurrence never divides by zero. It is rational in
the consecutive gaps with no poles for positive gaps. Every
entry of $L^\dagger L$ is of this form by taking relative
permutations between two cosets.

The right side of the first identity in (4) is rational too.
Its channel projectors are independent of the gaps and its
denominators in (3) are positive. Equality on the product of
all integer gaps at least $t$ gives equality of rational functions
by clearing denominators and using the univariate polynomial
identity successively. Evaluation at all positive integer gaps
is therefore justified on the **same induced space**, even when
the skew dimension drops.

### Normalization and kernel

The vertical stack $(t^q)$ occurs once on both sides of (2).
On the skew side its $t$ full vertical strips are forced.
On the induced side each band is stacked vertically, the
transpose of the highest sum. Restricted to any pair in this
channel the two factors must stack to $B_{ij}$ by the width
and height bounds. Its image under $T$ is the old highest
line times the full determinant columns up to sign, so $A$
has norm one there. This gives the other two identities in
(4), without evaluating the pivot product.

The [rectangular LR rule](../recoupling/crossed-hahn.md#1-statement),
or its transpose, gives exactly the shapes in (1).
Divide (3) by the stacked value. For row $r$ move $u_r$
boxes from the right end of row $a+b+1-r$ of the stack to
the end of row $r$. Their content ratios give (1).
If $u_1>d$ there is a zero factor at $r=1,c=d+1$.
Otherwise every factor lies in $(0,1]$. This also shows
$G_{ij}$ is positive semidefinite at all the integer shifts.
The factors for overlapping pairs need not commute.

## 3. All pair readouts within the gate budget

Use $t=2\ell=O(K^{1-\gamma})$, $q\le K$,
$k=O(1+K^\gamma)$, $m\le M=O(K^{2-\gamma})$ and
$0<\gamma<\delta/12$. The following operations are conditional
on the same [collective resets](collective-reset.md) as the seed
reduction. No inverse success probability is included in their costs.

**One common encoding.** Convert the induced coordinates to
$\mathcal D$ in tensor slots. In band $i$ an explicit starting
index for $[Q_i]$ is column reading, a product of $t$ normalized
alternating words of length $h_i$. To fix the row-probe gauge of
§1, compare a column-reading tableau to row reading by sorting
its labels within the array of boxes. In a reduced sequence of
legal adjacent swaps the all-exchange coefficient is positive,
and the permuted alternating words have positive sorted-word
coefficient. This fixes the positive identification. Use
[carrier substitution](band-routing.md#1-interfaces-and-reseeding)
to replace the starting index by the supplied one, then move
slots by the coset shuffle. Erase the allocation using the band
of each tensor letter. The disjoint band operations cost
$\widetilde O(M^{3/2})$ with [dyadic routing](wreath.md#one-bucket-at-a-time).

The pair operators commute with $S_m$. Perform **one** global
slot carrier extraction, keeping the original tableau index,
and substitute column reading for that carrier $\beta$.
Every type in $\mathcal D$ has width at most $kt=O(K)$ by
the product of rectangles. Compress each alternating run to
the occupied sites of one physical row, with the sign of sorting
the letters. The [signed slot conversion](determinant-seed.md#5-counting-the-two-actions)
uses a list of the occupied columns before layout. The common
array has $\beta_1$ rows and $q$ columns. This step and its inverse
cost $\widetilde O(M^{3/2}+K^2)$.

**One pair.** Restrict the physical array to the columns of bands
$i,j$, gathering both sets in a common order with the fermionic
sign of the mode permutation. The type of $U(a+b)$ on these
columns is precisely $\mu$ of (1). Indeed, before compression,
fix the set of slots occupied by the two bands. Schur–Weyl
duality identifies this unitary label with the permutation type
on those slots. Inside that fiber the induced pair operator
uses exactly this isotypic decomposition. Varying the allocation
and the other letters gives the full operator. Compression by
alternating slots intertwines the column action and hence
preserves its type projectors.

Reset on this subarray, copy the highest counts and undo the
reset. The other columns are spectators after the signed mode
reorder. Compute a function of the label and reverse the readout.
This works also for controlled phases and for a flag rotation
with success coefficient $f_{ij}(\mu)$. For zero channels test
$u_1>d$ first. Otherwise compute the product to the required
additive precision with guard bits for $O(K^2)$ factors in
$[0,1]$. Squared tolerance suffices before conversion to a
rotation. The type projectors preserve the original determinant
constraints since they commute with both block subgroups.
They preserve the global slot substitution as well. Thus all
work except the intended output can be cleared on the ideal
images, with the usual error telescoping.

**Total.** Even charging $O(K^{3-\delta})$ up to logarithms for
every pair separately, the common encoding, all readouts and
their inverses cost
$$
       \widetilde O\left(M^{3/2}+k^2 K^{3-\delta}\right)
                   =\widetilde O(K^{3-3\gamma/2}) .             \tag{5}
$$
This is the cost for one traversal, for example to realize (4)
as the joint success block of separate flags. It also covers
a sequence of individual pair phases. Each pair gate is applied
in the common physical encoding, with no intermediate symmetric
transform. One may use a fixed sorting schedule with empty
padding and a polynomial split of the clean error.

## 4. What remains for an unrestricted circuit

Let $\iota$ attach $e_\theta$ to the Levi tensor and let
$\Pi_\Lambda$ be the total $U(q)$ type projector.
All inputs of $\iota$ have weight $\Lambda$.
Thus the projected output is in the highest space of that type,
whose orthonormal basis consists of the $T$ images of the skew
tableaux by ordinary Pieri branching. We have
$$
       \Pi_\Lambda\iota=T A^\dagger,\qquad
       T=u(\Pi_\Lambda\iota)\,u(L)^\dagger,                     \tag{6}
$$
where $u$ denotes the polar partial isometry. This follows from
(2), $b_0>0$ and surjectivity of $L$. The first projection in
(6) admits the same one-time column-reading substitution and a
reset on all columns including the old array. A success block
for $L/\sqrt{[S_m:H]}$ uses the grouped path insertion, the
controlled skew action of the coset representative, then
unpreparation against the uniform coset. These are contractions
with the required polar factors. They do not supply those factors
at unit scale.

### A single QR factor also suffices

There is an alternative that removes the first change of basis
on the input entirely. Retain only those columns of $L$ whose
stable shuffle of the internal tableaux is a *legal skew word*.
Reading the band of each new box and the local tableau within
each band specifies exactly one column per skew word. These labels
are reversibly interconvertible by sorting the slot records.
Denote restriction to these columns by a subscript $0$.

Order the skew words and the corresponding columns by increasing
inversion count of the band sequence, using matching tie breaks.
Then $L_0$ is upper triangular with positive diagonal. In fact
apply a reduced adjacent word of the stable shuffle to the grouped
seed. Every crossing in the all-exchange history reverses two
boxes whose relative orders disagree between two legal words,
so they are incomparable. This unique history has strictly
positive amplitude and gives precisely the desired skew word.
Every other history uses fewer exchanges. Its band inversion
count is strictly smaller, even if it also changes the internal
order of some band. This proves triangularity without applying
an inverse at any overlap.

It follows that the thin QR decomposition with positive diagonal
is exactly
$$
            \Pi_\Lambda\iota_0=T\,(b_0 L_0).
$$
Thus a direct implementation of the **orthonormal factor** in
this order suffices as well. The operator on the left acts on
physical column words. The triangular factor is fixed by the
stable shuffles, so no freedom remains to rotate the input copies
or choose new phases. This identity does not justify computing
the orthonormal factor by inversion at low precision.

In particular it would suffice to implement the two **normalized**
transfers in (6) on their relevant subspaces, with adjoints, at
$\widetilde O(K^{3-(1+\tau)\gamma})$ for any $0<\tau\le1/3$.
Use the [determinant carrier adapters](determinant-seed.md#5-counting-the-two-actions)
with cost $\widetilde O(K^{3-4\gamma/3})$ to pass between
the supplied path and the singleton isometry. The
[one-path reduction](determinant-seed.md#1-sufficient-target)
would then give a strict saving for the unrestricted transform
under its existing hypotheses. Formula (5) only prices the
individual pair operations, and the
[staircase conditioning obstruction](color-polar.md#5-conditioning-on-the-required-multiplicities)
still applies to the direct amplification of the product.
The [finite checks](../../../tests/test_color_tiles.py) test
the projection, products and overlaps at small sizes.
