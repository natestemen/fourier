# Remove mixed signs from all internal nodes

There is a reduction of the [word tree](color-quasilinear.md)
in which every node below the root uses only **ordinary** unitary
highest-weight resets. Converting the thin part of a highest word
to the opposite sign uses another balanced tree. Its cost is
quasilinear **under the two pure reset bounds below**. At the root
the residual mixed problem can be confined to one induction of two
highest copies, one unusually wide and the other unusually tall.
No small-overlap projections or control by an unknown parent shape
are needed.

The shape promises and costs matter. A reset priced quadratically
in the alphabet even for very short words does not give the claimed
implication. The general pure reset bounds, the remaining root
coupling, and the public tableau embedding are open.

## 1. Pure reset interfaces

Use the [position action on signed words](../growth/hook-recursion.md#1-the-signed-word-transform).
An adjacent transposition supplies a minus sign just on two equal
negative names. A positive highest copy of position type $\nu$
is the usual Schur–Weyl embedding in words on $a$ names with
$U(a)$ index highest. Its histogram is $\nu$ padded by zeros.
For negative words use the same construction after transposition.
In detail, multiplication by the inversion parity of the word
conjugates the all-negative position action to sign times the
all-positive action. A swap of different names changes inversion
parity, while a swap of equal names does not. Under this convention
a negative highest copy of position type $\nu$ has histogram
$\nu^\top$. The overall phases of individual copies are immaterial.

A pure reset is an isometry on ordinary quantum words. In
abstract Schur–Weyl coordinates its action is
$$
       |P\rangle_\nu|z\rangle\longmapsto
       E^+_\nu|P\rangle\,|\nu\rangle H_\nu|z\rangle .
$$
Here $P$ is a position tableau, $z$ ranges over all copies,
$E^+_\nu$ is the **specified highest** embedding and $H_\nu$ is
any isometry into retained history. No decomposition is supplied
on input. By the parity conjugation, with undoing on the output,
this gives a negative reset to $E^-_\nu$ using the same ordinary
circuits. The transposed convention on the standard tableau
cancels between input and output. The only conversion on the
exposed shape label is classical transposition.

Use these proposed gate hypotheses with fixed polylogarithmic
factors, coherent sizes, spectator registers and clean adjoints
on the image. History records can remain as passive outputs.

* **Square scale.** Words of length at most $m$ with $O(\sqrt m)$
  names, arbitrary position type and histogram, cost
  $\widetilde O(m)$.
* **Rectangular scale.** Words of length at most $hw$ with $2w$
  names on position types of at most $w$ rows and at most $h$
  columns in the **ordinary positive convention**, cost
  $\widetilde O(hw)$. Only $h=O(w)$ and inputs of at most $h$
  occurrences per name are needed.

The $h\ll w$ cases of the second bound need particular attention.
No fixed alphabet-size charge of order $w^2$ per such call has
been included. In contrast to the full signed reset, neither
primitive couples positive and negative names.

## 2. Turning a rectangle by merging rows

Given a positive word on at most $H$ names, promised to have
position type of width at most $w$, where $H=O(w)$, one can
output a negative highest word of that same type on at most $w$
names, with histories. The input need not be highest. The
assumed rectangular cost gives $\widetilde O(Hw)$ total gates.

Use a balanced binary tree on the $H$ names. At every split store
the subset of slots belonging to each child, with their internal
relative order. At a leaf with $l$ copies of one positive name,
replace the repeated letters by the **uniform positive** sum of
all orders of $l$ distinct negative names $1,\ldots,l$.
This is invariant on those positions, as required. The promise
implies $l\le w$ by horizontal Pieri. Lengths and subsets in this
paragraph are coherent. No measurement is intended.

At a node on $h$ original names, interleave the two child words
with disjoint ranges of $w$ negative names each. The ranges recover
the subset, which must be erased. Use the negative version of the
rectangular reset. The resulting negative highest word can discard
its unused names beyond $w$. Keep the history, including the type.
Every output count is at most $h$.

Here are the representation promises at intermediate nodes. Fix
the positions of a set of $h$ original names. The projection onto
this assignment commutes with permutations within those positions.
The action on them is a subgroup restriction of the entire input,
so their type is a subdiagram of a type of the input. In particular
its width is at most $w$. Its height is at most $h$ by ordinary
Schur–Weyl duality on the original subword. After the lower merges
the position action is intertwined, hence these same bounds hold,
even after resolving any invariant child histories. At the current
merge the negative names convert this position type to the
**transposed** ordinary type for the actual reset. This gives
precisely the $w$-by-$h$ promise of §1. Interleaving two
disjoint alphabets intertwines the adjacent action both within
and across children. Across children the exchange changes only
the placement, with no sign. Thus the construction is equivariant
at every node. It is not necessary that the intermediate tableau
labels be decoded.

The actual registers can be packed using $hw$ slots per node.
The capacity per depth totals $O(Hw)$. Reversible sorting and
stable interleaving with padding, parity phases and preparations
of the uniform permutations cost $\widetilde O(Hw)$ in total.
At an internal node no input placement survives as a spectator.
At a leaf the old repeated name is known and its length is
recovered from the new word. Passive histories are invariant
under position permutations. On one fixed input copy of $[\nu]$
the root output is $E^-_\nu|P\rangle$ times a fixed spectator,
independent of $P$, by Schur's lemma.

The negative-to-positive version interchanges height and width.
One may derive it by applying inversion parity at both ends with
the global sign twist. Equivalently, use an alternating sum of
distinct positive names at a negative leaf, with positive
resets at internal nodes. The subgroup argument for the negative
input uses the parity conjugation, or the fact that all
occurrences of a selected name are in its selected subword,
so its equal-name signs restrict exactly.

## 3. A physical compression below the root

Take $d=\lceil\sqrt m\rceil$. Suppose a signed word has length
$m$ and at most $4d$ names of each sign, without any frequency
cap. Separate its positive and negative positions and keep the
placement. Apply two square-scale pure resets, obtaining shapes
$A$ of height at most $4d$ and $B$ of width at most $4d$.
At this point the two subwords are highest. The following
operations process the two pieces independently.

* In the positive word keep the first $d$ row names positive.
  The remaining names have shape $A_{>d}$, of width at most
  $\lfloor m/(d+1)\rfloor\le d$ and height at most $3d$.
  Convert them to at most $d$ negative names by §2.
* In the negative word keep the first $d$ column names negative.
  The remaining names have the shape to the right of column
  $d$ of $B$, of height at most $d$ and width at most $3d$.
  Convert them to at most $d$ positive names by §2.

It is important here to split by whole names of a **highest**
word. In the positive convention, every root operator $E_{ij}$
for $d<i<j$ annihilates the incoming state. It changes only the
selected letters and preserves their position set. At any fixed
placement the selected word therefore remains highest for that
subgroup, with the stated histogram. For the negative version
the inversion parity across the two blocks depends only on the
placement. This gives the identical argument with the transposed
shape. A random split inside each name would not have this
property.

Interleave everything again. For each sign, the $d$ names kept
from that sign and the $d$ new names coming from the opposite
sign use disjoint ranges. The four ranges thus recover the four
sets of positions. Uncompute the placements, and maintain any
saved shapes, subword lengths or internal histories as passive
spectators. This is an equivariant isometric compression to
**at most $2d$ names per sign**. The highest word from a square
reset may have a very frequent name. No refinement is needed at
internal nodes since the next square reset has no histogram cap.
The two turns each cost $\widetilde O(d^2)$ under §1.

The leaves of the [permutation tree](color-quasilinear.md#2-how-to-avoid-reading-either-child-tableau)
start with one positive name. Disjoint child alphabets at a
parent use at most $4d$ names per sign. The preceding compression
can therefore be used independently at every nonroot node.
The total cost remains $\widetilde O(n)$ with the hypotheses of
§1. This gives **no universal output copy yet**. Different
histories may still carry different multiplicity directions of
the same parent type. That distinction is harmless below the root.

## 4. The residual root coupling

Use the same preprocessing on both the actual root and the
[calibrating prefix](color-quasilinear.md#3-calibrating-the-root-with-one-fixed-shape).
The latter may skip frequency refinement, since its alphabet
already fits. Let $m=n$, $d=\lceil\sqrt n\rceil$, and $D=4d$.
After separating the two signs and applying pure resets, the
active representation for fixed shapes $A,B$ is
$$
      \operatorname{Ind}_{S_{|A|}\times S_{|B|}}^{S_n}
           \big(E_A^+[A]\boxtimes E_B^-[B]\big),
       \qquad \ell(A)\le D,\quad B_1\le D.
$$
The induced placement is part of the input. The shapes are
retained controls. The following tests are on these child shapes,
before reading the parent shape $\lambda$.

1. If $\ell(B)\le D$, turn the negative word to positive using
   §2 and $w=D$. Merge the two positive words, with disjoint
   alphabets, by a single square-scale reset on at most $2D$
   names. Thus $\ell(\lambda)\le 2D$ and we have $E_\lambda^+$.
2. Otherwise if $A_1\le D$, do the opposite. This yields
   $E_\lambda^-$ with $\lambda_1\le 2D$. If
   $\ell(\lambda)\le 2D$ as well, turn the whole output
   to $E_\lambda^+$ by §2, with labels padded to $2D$.
3. The **only remaining call on mixed signs** needs
   $A_1>D$ and $\ell(B)>D$. Require that on this family the
   induction be reset to a common physical copy on each output
   type, with arbitrary copy histories. The output convention
   must agree with steps 1 and 2 on any overlapping types.
   Specifically, require $E_\lambda^+$ for height at most $2D$,
   then $E_\lambda^-$ for width at most $2D$, and otherwise
   any fixed common choice in $O(d)$ signed names per sign,
   for instance the row-then-column copy of the
   [signed tree](color-quasilinear.md#1-the-two-operations).
   In this last branch the output need not have a prescribed
   multiplicity phase.

The third test implies $\lambda_1>D$ and $\ell(\lambda)>D$
because both child shapes are subdiagrams. The converse is
unnecessary. Step 3 may also be reached for a type occurring
in steps 1 or 2. This explains the common-copy condition.
All the maps preserve the slot actions and their pure histories
are invariant. Consequently the common output is tensored with
an isometry of the old copy register and spectators, regardless
of how many child shapes contribute to one parent. This is
exactly the property required for the root swap. Nothing about
a type outside the balanced box may be discarded for a worst-case
clean bound.

One can increase $D$ by any fixed polylogarithmic factor with
the same cost conclusion by increasing the public caps in §1
by polylogarithmic factors. The old initial alphabet stays at
$4d$ per sign. This requires the root coupling only for
simultaneously wide and tall children in opposite orientations.

### A further restriction on the hard call

One can require **every** row in the positive child of step 3
to have length greater than $D$. Split the highest $A$ after the
last such row. Turn the rest to negative on $D$ names and
interleave with $B$. A pure negative reset yields a shape $B'$
with $B'_1\le 2D$ and $\ell(B')\ge\ell(B)>D$, since $B$ is a
subdiagram. Keep the outer placement of the long rows against
this merged child. This changes the negative alphabet bound
from $D$ to $2D$ but reduces the positive alphabet to at most
$\lfloor n/(D+1)\rfloor$. The same argument works with signs
exchanged.

Alternatively split **both** children before turning either
one. Leave the $a$ rows of length greater than $D$ and $b$
columns of height greater than $D$ alone. Convert the short
columns to positive, then merge them with the short rows by
a pure reset. Its shape $C$ has both dimensions at most $2D$,
by the bounds on the height and width of an induced type.
Each long piece separately forces the rectangle $b^a$ into every
output shape, since $a,b\le n/(D+1)<D$. Thus the two long
pieces alone couple in the full-rectangle region of the
$(a,b)$ hook. The third piece $C$ and the three-way placement
are still active. The full-rectangle promise for the first pair
does not resolve the three-way coupling.

## 5. Consequence and scope

Suppose both pure reset bounds of §1, the final restricted
coupling in §4, and the [single public embedding](color-quasilinear.md#1-the-two-operations)
all have quasilinear cost at their respective sizes. Then the
full two-index Young QFT costs $\widetilde O(n)$ elementary
gates. Use the internal compression of §3 up the tree. At its
root and on the public calibration apply §4. Once the common
physical copy agrees, the [swap and four-use decoder](color-quasilinear.md#3-calibrating-the-root-with-one-fixed-shape)
work unchanged, with no need to read the internal histories.
Public padding, sorted joins, retaining the coherent branches
and reversing ideal images cost only polylogarithmic factors.
Divide the requested error over polynomially many calls and
telescope on ideal images with spectators.

The hard mixed call is still a coupling of unrestricted
multiplicities. The pure resets are separate open gate problems,
particularly in the square regime. The reduction shows where
a mixed-sign algorithm is essential to this construction. It is
not an unconditional power saving or a lower bound.

## 6. Finite checks

The [reference implementation](../../../experiments/word_super.py)
uses explicit tableaux to realize ideal pure resets at tiny sizes.
The [tests](../../../tests/test_word_super.py) turn words in both
directions, compare the history across all position tableaux of
each tested copy, check orthogonality for two copies of type
$(2,1)$ and verify the highest-subword property at fixed
placements. They test the reduction, leaving the gate bounds open.
