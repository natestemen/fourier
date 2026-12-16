# Opposite signs give an exact exterior-power window

This lemma concerns a rectangle inside the [signed Pieri stream](batched-induction.md).
It includes activations, forced detours, overlapping diagonals and all
changes in the number of interlacing nodes. It acts on the opposite
one-dimensional character of the window positions. A reduction for
arbitrary window representations is a separate problem.

## 1. Boundaries and normalization

Let $R$ be the old endpoint at the right edge of the window, $S$ the
emitted shape at the left edge, $\kappa$ the old shape on entry, and
$T$ the emitted shape on exit. There are $h$ positions, including $s$
stars. The final number of inserted boxes is
$k=|S|+h-|R|$, and the initial number is $k-s$. In particular

$$
 |R/\kappa|=h-s,\quad |S/\kappa|=k-s,\quad
 |T/S|=h,\quad |T/R|=k .
$$

Take the sign of the insertion strip to be $\sigma=+1$ (horizontal)
first. Both $S/\kappa$ and $T/R$ must be horizontal. Restrict the $h$
positions to the alternating character, so $R/\kappa$ and $T/S$ are
vertical and $s\in\{0,1\}$. Indeed two stars already support the
trivial character of their exchange. The sector is empty if the required
shapes or sizes do not exist.

Use contents (column minus row). For a legal vertical word $w$ of
length $j$ put

$$
 V(w)=\frac{(-1)^{\operatorname{inv}(w)}}{\sqrt{j!}}
       \prod_{a<b}\sqrt{1-1/(w_b-w_a)} .
$$

This is the unit skew eigenvector in the increasing-content gauge of
[§2 of the batch note](batched-induction.md). The output coefficient
for each legal order $q$ of $T/S$ is $V(q)$. The input coefficient of
an order $p$ of $R/\kappa$ with $s$ stars interleaved is
$V(p_{\rm old})$ for $s=0$ and
$(-1)^{h-t}V(p_{\rm old})/\sqrt h$ for one star at position $t$
(one-based). This is the **star-last gauge**. Moving a star through
one letter changes the sign. The factor $1/\sqrt h$ normalizes the
$h$ orthogonal placements. The star is distinct from content zero.

## 2. Free, blocked and forced coordinates

Pad $R,S$ by zeros and choose $L$ at least their maximum length. Use

$$
 x_i=S_i+1-i\quad(1\le i\le L+1),\qquad
 y_i=R_i-i\quad(1\le i\le L).
$$

A necessary condition for either side to exist is weak interlacing
$x_i\ge y_i\ge x_{i+1}$, equivalently
$S_i+1\ge R_i\ge S_{i+1}$. To see the complete classification,
write $\kappa_i=R_i-e_i$ and $T_i=S_i+f_i$, with $e_i,f_i$ in
$\{0,1\}$. The constraints are exactly
$S_i\ge\kappa_i\ge S_{i+1}$ and $T_i\ge R_i\ge T_{i+1}$.
They also imply that $\kappa,T$ are partitions. Thus

* $x_i=y_i$ forces $e_i=f_i=1$. Call the common contents $F$.
* $y_i=x_{i+1}$ forces $e_i=f_{i+1}=0$. Delete both blocked labels.
* All other decisions are free, subject only to the cardinalities.

The ties are disjoint since each of the two lists is strictly decreasing.
Extra zero padding adds only blocked labels. Removing both types of ties
leaves strictly interlacing lists $X,Y$, with $|X|=|Y|+1$.

Make a single orthogonal matrix $U$ on rows $X\cup F$ and columns
$Y\cup F\cup\{*\}$. On free rows and free columns (including star)
use the ordinary interlacing matrix $A(X,Y)$ with its usual positive
star column. Put a $+1$ matching wire at each forced content and zero
between the forced and free parts. Order finite labels by **increasing**
content on each side, with the input star last.

**Claim.** For input subset $P$ and output subset $Q$, both of size
$h$ and containing $F$, the signed stream has coefficient

$$
                          \det U[Q,P].
$$

Here $P$ has one star precisely when $s=1$. The stream includes both
values of $s$ when available. No input mask is retained. This is the
restriction of $\bigwedge^h U$ to sets containing all forced labels,
which is itself unitary. Equivalently it is $\bigwedge^{h-|F|} A(X,Y)$
with the input and output cofactor signs for moving forced coordinates
to the front. Dropping the forced coordinates without those signs can
give wrong amplitudes.

## 3. The mixed kernel has a triangular determinant

Fix a **legal** ordering $q_1,\ldots,q_h$ of $Q$. Its differences
$q_b-q_a$ for $a<b$ never equal one, as that would reverse adjacent
boxes of a vertical chain. Put

$$
 D_q=\prod_{a<b}(1-1/(q_b-q_a))^{-1/2}.
$$

First use strictly interlacing parameters and let $A$ denote the
unshifted matrix. For each permutation $p$ of $P$ consider the expression

$$
 W(q,p)=\frac{\operatorname{sgn}(p)}{\sqrt{h!}}D_q
 \prod_{j=1}^h A(q_j,p_j)
 \prod_{a<b,\ p_b\ne *}\left(1+\frac1{q_a-p_b}\right).
 \tag{1}
$$

The permutation sign uses the star-last order. For the moment (1) is
just an algebraic expression. Section 4 identifies its limit with
the physical path contribution, including zero for illegal paths.

Write $A(q,p)=\alpha_q\beta_p/(q-p)$ for ordinary columns. The
alternating sum of (1) is a determinant with row functions

$$
 G_j(y)=\frac1{q_j-y}\prod_{a<j}\left(1+\frac1{q_a-y}\right).
$$

Each $G_j$ is a linear combination of $1/(q_a-y)$ for $a\le j$
by partial fractions, without polynomial part. Its diagonal coefficient
is $\prod_{a<j}(1-1/(q_j-q_a))$. The star column follows by multiplying
the column at a formal argument $y$ by $-y$ and taking $y\to-\infty$.
The same triangular change therefore applies to that column. Row and
column weights factor out of the determinant. The diagonal product is
$D_q^{-2}$, so

$$
  \sum_p W(q,p)=\frac1{\sqrt{h!}D_q}\det A[q,P],
$$

with the determinant in the *presented* row order $q$. Reordering
to increasing rows supplies the inversion sign in $V(q)$.

## 4. Identification at all integer boundaries

Delete the permanently blocked pairs first. They never move, since
neither label can be selected. On the remaining lists replace every
finite coordinate $u$ by $(1+\varepsilon)u$ and additionally increase
each forced **row** coordinate by $\varepsilon^2$. Keep the shift of
a processed row or an unprocessed column exactly one. For small positive
$\varepsilon$ all unshifted nodes strictly interlace, and every
originally positive integer gap between consecutive nodes exceeds
that integer. The unshifted matrix tends to $U$. In fact, as a pole
$x$ tends down to a zero $y$ with the other nodes separated,
$\alpha_x^2=(x-y)c(1+o(1))$ and
$\beta_y^2=(x-y)c^{-1}(1+o(1))$ with $c>0$ from the other factors.
Their shared entry tends to $+1$ and their other entries vanish.
Disjoint cancellations have independent limits. A zero approaching
a pole from above gives $-1$ on that pair, which is unused in the
blocked case.

Use (1) with these perturbed coordinates, summing over **all**
permutations before taking the finite limit. The following two tests
separate formal summands from actual stream paths.

1. For each forced content, the corresponding output must occur no
   later than its matching input. Otherwise the term tends to zero.
   Indeed the two small weights for that content supply a factor
   $O(\varepsilon^2)$. The only possible compensating pole is either
   the same-time matrix entry or one earlier-output/later-input mixed
   factor. Each tied pair has at most one such pole. All other factors
   stay bounded for a legal output order.
2. When a selected old content $y$ and selected output $x$ satisfy
   $y=x+1$, the output cannot occur strictly before the old letter.
   Such a mixed factor tends to zero. The preceding accounting bounds
   all forced-pair pole cancellations independently.

These two violations also have zero physical amplitude. A forced
box presented before it has been emitted is missing and must be
passed through immediately by the detour rule. In test 2 the unit gap
must be a neighboring gap $y_i-x_{i+1}=1$ after deletion of blocked
pairs, since no other finite coordinate can fit strictly between.
Equivalently $R_i=S_{i+1}+1$. Emitting the lower box while the old
upper box is still unconsumed would violate the horizontal-strip
condition. For any active path the upper boundary then has length
$R_i-1$ in row $i$, so it cannot support emitted length $S_{i+1}+1$
in row $i+1$. A detour that emitted this same lower box would require
a legal old ordering, which also excludes reversing the equal old rows.

An illegal old ordering is always killed by these tests. In a vertical
strip illegality reverses some adjacent same-column pair. Their
contents $y_i,y_{i+1}$ differ by one. The intervening $x_{i+1}$
must equal $y_{i+1}$, since equality to $y_i$ would block $y_i$.
Thus the lower box is forced and, by test 1, would have been emitted
before the upper box was consumed, violating test 2. This argument
does not assign a stream action to illegal input words.

For the remaining summands the local lists at step $j$ are obtained
by adding one to each previously emitted $x$ and subtracting one
from each still-future old $y$ (excluding the current input).
The lists interlace weakly at integer values. The same-row inequality
can only improve. A neighboring inequality could fail only if a unit
gap were shifted on both sides, excluded by test 2. At a neighboring
equality neither current label is involved, again by test 2 or because
both edits have already been counted. These pairs simply cancel.
A same-row equality occurs only at a simultaneous forced input and
output, by test 1. This is precisely a detour. The perturbed lists
strictly interlace and the selected entry converges to the active
entry or the matching $+1$ above.

It remains to check the weights. Before taking the limit, at each
selected output $q_j$ every future $p_b$ contributes
$1+1/(q_j-p_b)$ to its squared row weight. Each prior $q_a$ contributes
$(1-1/(q_j-q_a))^{-1}$. At a nonstar $p_j$ each prior $q_a$
contributes $1+1/(q_a-p_j)$ to its squared column weight, and each
future nonstar $p_b$ contributes $(1-1/(p_b-p_j))^{-1}$.
These follow by inserting the shifted factors into the residue and
reciprocal derivative. The mixed factors are positive for the retained
orders. The column-only square roots cancel against the formal
perturbed input weight $V(p_{\rm old})$, with the star adjustment in
§1 when needed. This perturbed weight is used only on legal orders
and tends to the actual input coefficient. The result is exactly
(1). This proves the determinant formula even when the unperturbed
intermediate matrices have changing sizes.

For each legal output word the resulting amplitude is
$V(q)\det U[Q,P]$. The signed output vectors are orthonormal and the
restricted compound matrix is orthogonal. Hence these amplitudes
already account for the whole norm. There is no leakage to other
window types. This conclusion uses unitarity of the original stream,
not an assumption about discarded paths.

## 5. Vertical insertion and the symmetric window

Transpose $R,S,\kappa,T$ and negate the contents. Use the preceding
determinant with finite labels ordered by **transposed** increasing
content and star last. In physical coordinates put $B$ equal to the
signed multiset of box contents of $S$ minus those of $R$. Multiply
the determinant by the following sign, with $P_0$ the nonstar inputs.

$$
 (-1)^{(1+s)(h-s)+\sum_{q\in Q} B(>q)+
                              \sum_{p\in P_0} B(\ge p)}.
 \tag{2}
$$

To check this, at each step write $D=B+\{\text{past }q\}
+\{\text{future nonstar }p\}$. The vertical entry divided by the
transposed horizontal entry has sign
$(-1)^{1+D(>q)+D(\ge p)}$ on an old letter by the phase rule of
the batch note. The extra one is the sign of the negated denominator.
This holds on a detour as well, since $q=p$ and the signed difference
has multiplicity $-1$ at $p$. A star has sign $(-1)^{D(>q)}$.
The two mixed comparisons for each earlier output and later old
letter sum to one. The old-old and output-output comparisons cancel
against the inversion signs of the transposed alternating vectors,
leaving the constant in (2). In detail the leftover parity is
$h-s+\binom h2+\sum_{j\ \rm old}(j-1)$ plus the number of old
letters after the star, which equals $(1+s)(h-s)$ modulo two.
The physical symmetric old and emitted path coefficients are positive.

## 6. Numerical reference and scope

Lean proves the ordered sum in §§2–4 in
[`pieri_minor`](../../../lean/Fourier/PieriWindow.lean) and the version
with nonnegative word weights and an endpoint sign in §5 in
[`vertical_minor`](../../../lean/Fourier/VerticalPieri.lean). These proofs
start from the filtered matrices of the two current diagrams.
[PieriResidues](../../../lean/Fourier/PieriResidues.lean) identifies
the residues with normalized Young coefficients for unequal boundaries.
[PhysicalStream](../../../lean/Fourier/PhysicalStream.lean) proves the
ordered formula using one representation matrix per placement and shows
why forbidden intermediate shapes give zero. [PhysicalCell](../../../lean/Fourier/PhysicalCell.lean)
sums the signed inputs and contracts the output strip to recover the
minor in either orientation, including the star.

[The exterior reference](../../../experiments/exterior_window.py) uses a
star-**first** storage convention for determinant columns and input
coefficients. Moving a star across $h-1$ old letters multiplies the
horizontal signed input and the determinant by the same sign. In
the transposed case it also changes the constant exponent of (2)
to $h-s$. These are just basis conventions. The [tests](../../../tests/test_exterior_window.py)
compare complete emitted-word amplitudes for both insertion signs,
including forced and excluded boxes, overlaps, the star, and content
zero. They enumerate 3,712 input columns with $|R|,|S|\le6$,
$1\le h\le5$, plus a larger separated example.

The determinant identity is a unitary statement on one character
sector. It can in principle use a shared one-particle transform on
antisymmetrized labels. The dense determinant evaluation in this
reference is only a check. Neither orbit preparation nor the cost
of coherent access to the shared transform is assumed free.
