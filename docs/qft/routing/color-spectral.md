# Reading a cut on a colored matching

On the image of the colored descent one can read a chosen branching
diagram without applying any inverse descent. This gives a circuit for
the **positive** square root in the [content recurrence](colored-jm.md).
It avoids recursively approximating a square root at every color.

Write $\mathcal W_\mu$ for [the descending isometry](joint-seed.md#6-a-sufficient-fast-circuit-on-the-paths-alone)
on singleton paths, including the final closed inverse at the empty
anchor. Colors start at zero, with each endpoint restored to its
original name. Let the anchor have $g$ distinct positive parts. Assume
that the anchor and all input peaks fit in a $K$ square and that
there are at most $M\le K^2$ tail letters on either side. Use the
[physical Bell](physical-bell.md) and [collective reset](collective-reset.md)
hypotheses with common saving $0<\delta\le1/2$.

A cut on V specifies a subset $B$ of its tail slots. In singleton
Fourier coordinates it reads the shape $\rho_B$ obtained by bringing
$B$ first and branching after those slots, always keeping the anchor
prefix. Equivalently it is the irrep label for the subgroup permuting
the old slots together with $B$. We can coherently copy that label
to a fresh register while retaining the matching, at cost
$$
                 \widetilde O\big((1+g)K^{3-\delta}+M^{3/2}\big).       \tag{1}
$$
A constant number of nested cuts on either side can be read together.
The subset flags and slot order can be quantum controls. This is a
clean operator bound on the specified image, with arbitrary references.
The extension in §3 also handles the orthogonal complement in the space
of colored permutations.

## 1. Keep the cut while compressing the indices

First use ordinary relabeling of the matching to put the requested
slots first. For several nested subsets, partition the slots by
successive differences. Use the same procedure independently on H.
The [cut action](band-grid.md#action-of-a-whole-band-at-a-cut) and
reversal of the unmatched slots intertwine the relabelings at every
level. Indeed reversing the two contents and replacing each $x$ by
$A-r-x$ preserves their axial distance.

Use one [carrier substitution](band-routing.md#1-interfaces-and-reseeding)
per interval between cuts, including the suffix. Keep the original
index and type and install column reading on V or row reading on H.
Each carrier is contained in the peak by restriction to a conjugate
of the initial subgroup. Thus each V interval now needs at most $K$
sign runs and each H interval at most $K$ trivial runs. The operator
copying the requested shapes commutes with each interval action.
Consequently this substitution can be undone after readout, including
on entangled multiplicities. Using the [three-halves circuit](slab-free.md)
costs $\widetilde O(M^{3/2})$ for these substitutions and their inverses,
since all the controlled actions are just permutations of endpoints.
On already compressed inputs with the cuts between runs this step
can be omitted.

Compress each matching orbit to its list of signed hit tables. For a
fixed pair of runs and color there is at most one hit, as a simultaneous
exchange of two such edges would fix the matching and negate its
coefficient. For each level use [signed placement](band-grid.md#3-crossing-a-rectangle-with-an-open-boundary)
with the still unmatched slots first and partners in consumption order.
Reverse the lists of remaining runs and the order within each remaining
run for the next level. In the increasing-content gauge the singleton
path coefficients agree under reversal because both the order and
the contents reverse. Any change of the physical reference order
within a V run contributes the parity of that change. Equivalently
one can undo the signed placement maps one level at a time in the
actual reversed coordinates. This fixes phases even in superposition
over the hit tables. The last table is already the physical closed
inverse at the empty anchor. With a constant number of intervals,
$\widetilde O((1+g)K^2)$ gates suffice for these layouts.

## 2. Reassemble and read

Apply the [bottom-up circuit](joint-seed.md#6-a-sufficient-fast-circuit-on-the-paths-alone)
to these tables. It uses the two index transfers, normalized reversals
and phase corrections. The circuit starts with the terminal physical
table, so no path inversion or growth call is needed. It returns the
ordinary closed array
$$
 X(h_V(\mu)u,h_H(\mu)w)
$$
for the substituted signed paths $u,w$. Its cost is the first term
of (1). In particular there is no access to copies of $u,w$ or of
the intermediate peaks.

On the array comprising the V prefix rows through the requested cut,
reset the **column** group, copy its highest counts, then undo that
reset. The column representation on this subarray has type $\rho_B$
by the definition of the V branching path. Rows after the cut are
spectators. The corresponding H operation uses a prefix of columns
and the row group, transposing the reported partition. These labels
commute on the closed path basis. Variable prefix sizes can be padded
to fixed positions by giving each interval a public bank of empty
runs. The surviving run counts and their partition into intervals
are already available from the saved types.

Undo the reassembly and the substitutions. Every spectral projector
used here maps the promised image to itself, preserving the peak
and the required interval character sectors. Thus the adjoints are
called on their ideal images in the usual error telescoping argument.
Sorting, copying the controls and all bounded-precision arithmetic
fit (1).

## 3. A projector onto the valid image

There is also a version with controlled behavior on **all** colored
matchings. Test that the state comes from the stipulated space of
paths, optionally imposing a smaller public set of admissible peaks,
such as diagrams inside the child frame. For such frame tests the
cost is still (1). A general predicate adds its evaluation cost.
The key is surjectivity onto a testable subspace of the closed array.

First consider the signed tables with given run lengths. Within the
closed grid, fix the row and column weights to their prescribed
values, including the two highest prefixes. Require the full shape
to be an allowed peak. On the first $A=\mu_1$ rows require row-group
type $\mu^\top$, and on the first $r=\ell(\mu)$ columns require
column-group type $\mu$. The weights on both prefixes are already
their highest weights. Empty prefixes have trivial tests. Thus the
subspace is exactly the span of
$$
           X(h_V(\mu)u,h_H(\mu)w)
$$
over **all** admissible pairs of signed paths. Indeed the two
prefix types specify the branching shapes there, and the prescribed
highest weights specify their unique prefix lines. Conversely every
such closed basis vector comes from a signed descent. This is why
the test is sufficient as well as necessary.

For arbitrary singleton matchings first substitute the interval
indices as in §1. Reject interval types outside the $K$ square
before compression. For each retained type $\beta$ on a V interval
add the test of type $\beta^\top$ on its group of physical rows.
For type $\alpha$ on an H interval require type $\alpha$ on its
group of columns. This extra condition matters because the run
characters alone can occur in several different tail types.
To check the correspondence, take the exterior array on just
the selected V rows. In each fixed degree its row and column
types are transpose partitions by exterior duality. Expanding
row occupations into alternating tensors of column names gives
the column type $\beta$ exactly on the matching $S$-carrier
$[\beta]$ by Schur–Weyl duality. The prescribed row weights are
$\beta^\top$, giving its unique highest line, precisely the
column-reading substitution. Interchanging rows and columns
twists singleton permutations by sign, so the transposed V
carrier on the H interval is $[\alpha^\top]$. The physical
column type and weights are then $\alpha$ as required.
The prefix and interval subgroups on each axis have disjoint
support. The two axes commute. Their type projectors also
commute with the total shape and with the weight tests.
All these tests use a constant number of nondestructive resets
on the respective subarrays, with fermionic signs for any
mode reorderings.

Let $R$ be the implemented reassembly unitary, including its
workspace. Require that workspace to be zero at the closed end,
besides the prescribed saved controls. Let $Q$ denote this joint
test and let $P$ be the desired projector at the colored end
with work initialized. On a fixed control sector the ideal
reassembly is an isometry $V$ from $P$ **onto** $Q$. The
implementation need only satisfy $\|RP-VP\|\le\epsilon$.
Indeed $Q=VPV^\dagger$ implies
$$
          \|R^\dagger Q R-P\|
            =\|Q-RPR^\dagger\|\le 2\epsilon .
$$
This estimate places no requirement on the action of $R$ on
invalid histories. The same argument applies to the exact carrier
substitution with its saved index, or one can work separately in
each type and saved-index block. The implemented substitutions and
the tests add their own errors. Phase or copy the joint test
coherently and conjugate back. In particular one may read a cut
on valid inputs while acting as the identity on invalid ones,
since the cut projection on the closed side preserves the joint
test space. This extension need not agree with any chosen
algebraic recursion outside the image.

## 4. One selected content or a whole strip

For slot $i\notin B$, read $\rho_B$ and $\rho_{B\cup\{i\}}$ in that
order. Their one differing box gives the content $y$. This is the
eigenvalue of the sum of transpositions between $i$ and all slots
in the old prefix or $B$. In particular $B=\varnothing$ gives the
old-prefix star, and taking every other tail slot gives the last
Jucys–Murphy operator $Y_i$. The same two-cut circuit for an entire
interval gives both endpoints and hence its skew diagram. For a
single signed strip that difference specifies the full added strip.

For the child of a frame of width $a$ and height $r$ with $a+r>0$,
the Julia reflection needed on its admissible sector is the direct
sum over $y$ of
$$
 \frac{1}{a+r}
 \begin{pmatrix}
  2y-a+r & 2\sqrt{(a-y)(r+y)}\\
  2\sqrt{(a-y)(r+y)} & a-r-2y
 \end{pmatrix}.
$$
Read $y$, apply this one-qubit operation, and erase $y$ by the reverse
circuit. The off-diagonal sign is positive. Both endpoints have
exactly zero off-diagonal entry. One can define any unitary, for
example the identity, for $y$ outside $[-r,a]$. For integer $y$ it
suffices to evaluate the two nonnegative factors before taking the
square root and to use $O(\log((K+2)/\epsilon))$ working bits with
a sufficiently large constant.

## 5. Which query counts would give a saving?

For the balanced staircase put $K=q=kt$ up to a constant,
$g+1=k$, $M=kt^2=q^2/k$ and $k\asymp q^\gamma$. The comparison
scale is $q^3/k$. A circuit using $k^c$ arbitrary cut queries at
price (1) therefore has cost ratio
$$
      \widetilde O\big(k^{c+2}q^{-\delta}+k^{c-1/2}\big).
$$
For $c<1/2$ and $(c+2)\gamma<\delta$ both terms save a power.
If the interval characters are kept throughout, with $O(q)$ runs
and cuts between runs, only the first term remains. In this latter
case any fixed polynomial number in $k$ of such reads fits by
choosing $\gamma$ sufficiently small. This includes coherent
selection of which existing run to read. Creating new character
sectors or changing the cuts inside runs would need separate
accounting.

When only the cut controls change, keep the closed array between
reads. For $k^c$ consecutive reads on this same signed path system
the price drops to $\widetilde O((k+k^c)q^{3-\delta})$ plus the
cost of entering or leaving the signed sector. Moving the selected
prefix into a bank of padded rows, with the required fermionic
parities, costs $\widetilde O(q^2)$ per read.

These reads preserve the encoded input. They do not, by themselves,
convert the multiplicities to or from their branching basis. Even
with the carrier step omitted, charging one reassembly per strip for
all $2t$ balanced V strips exceeds the budget. The remaining question
is how to use a small number of whole-interval operations.

## 6. Why simply projecting a block shuffle is expensive

For a test of these cut projectors take the
[balanced staircase](balanced-rank.md) with $k$ disconnected squares
of side $t$. On one singleton path let $P_+$ select tableaux that
finish the squares one at a time, from top to bottom. Let $P_-$
select the reverse order. Specifying the $k-1$ cuts after multiples
of $t^2$ suffices for either projector. Let $w$ reverse the $k$
intervals of letters while preserving order inside each one,
and let $T$ move the squares in that way, keeping each internal
tableau. On this fixed-peak space the literal skew action $D$ has
$$
 P_-D(w)P_+ = s\,T P_+,\qquad
 s=\prod_{a<b}\prod_{x\in a,\ y\in b}
       \sqrt{1-\frac{1}{(c(x)-c(y))^2}}
   \ \le\ \exp\!\left(-\frac{(k-1)t^2}{32}\right).
$$
Here $a,b$ index squares and $c$ is the content. Use a reduced
sequence of adjacent exchanges for this block reversal. Its length
is $\binom{k}{2}t^4$, exactly the required increase in inversions
of the square names along the path. Each Young generator can increase
that count by at most one. Only taking the exchange term every time
reaches the target. Each box pair in different squares meets once,
giving the same positive coefficient for every choice of internal
tableaux. Adjacent squares alone contribute $(k-1)t^4$ factors
with $|c(x)-c(y)|\le4t$, proving the estimate.

This calculation transfers directly to the matching image by
equivariance. It concerns one literal permutation followed by
projection, even if the projectors are available for free. Ordinary
amplitude amplification of this overlap would take exponentially
many uses. Other ways to prepare the grouped sectors or rotate
between them remain possible.

## Checks

The [finite tests](../../../tests/test_color_spectral.py) compare
the closed-image criterion with the independent common kernel
of fermionic raising operators on the prefix blocks. They add
one nontrivial carrier-line constraint on each side, check the
resulting projector against relabelings of the colored matching,
and verify the prefix content sum by a separate transform on the
subarray. They also check the projected block shuffle on all
internal tableaux of small squares. These tests concern the ideal
identities, with the reset and Bell costs taken as hypotheses.
