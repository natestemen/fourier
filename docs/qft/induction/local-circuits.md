# From interlacing matrices to coherent Young circuits

This note supplies the local interfaces of the
[three-halves recurrence](../routing/three-halves.md). It uses the
[open-cell identity](../routing/band-grid.md#3-crossing-a-rectangle-with-an-open-boundary),
the [ribbon identity](two-dimensional.md#5-exchanging-two-adjacent-signed-runs) and the
[exterior compiler](../compiler/exterior-compiler.md). The costs below
are per call. They include inverses, erasure, coherent lengths and
arbitrary superpositions of the promised inputs.

## Statement and gate model

Let $N\ge2$ bound areas and coordinate magnitudes, $0<\tau\le1/2$,
and $L=1+\lceil\log_2((N+2)/\tau)\rceil$. Changing the coordinate
cap by a polynomial factor changes $L$ by at most a constant factor.
Use canonical zero padding, fixed public wire layouts, and bounded-arity
Clifford+$T$ gates. Error is operator norm on the clean promise, comparing
all wires with the ideal map, with an arbitrary reference allowed.
Let $G_E(K,\tau),S_E(K,\tau)$ bound gates and live qubits of the
free exterior map at public mode capacity $K$ on $O(\log N)$-bit
coordinates, including its shared data, phases and cleanup. Its
[precision analysis](../compiler/exterior-resources.md) is independent
of the following reductions.

| Operation | Gates | Live qubits including temporary data |
| --- | --- | --- |
| One open cell, $K=O(1+\sqrt N)$ | $G_E(K,\tau)+O(K L^3)$ | $S_E(K,\tau)+O(K L^3)$ |
| One ribbon exchange, $K=O(1+c_1+c_2)$ | $G_E(K,\tau)+O(K L^3)$ | $S_E(K,\tau)+O(K L^3)$ |
| One signed run, length cap $h$, interval cap $c$ | $O(h(c+1)L^7)$ for $h\ge1$ | $O((h+c+1)L^6)$ |

Here $c_1,c_2$ bound the numbers of straight intervals of the two
strips in **both** orders. One can use the public length caps, or
the corner bound at each endpoint plus one. A run with public
length cap zero needs no conversion. Since $K=O(N+1)$, the
exterior proposition gives $G_E=O(KL^7)$ and $S_E=O(KL^5)$.
Each row of the table costs a single local error allowance $\tau$,
including all iterations of a signed conversion.

A fixed bitonic sort of $m$ records of $O(L)$ bits uses
$O(m L^3)$ gates and at most that many bits of retained history for
$m\le N^{O(1)}$. This includes stable tie breaking by original
position. Segmented scans, stable compaction, and joins by sorting
use the same bound. A join with multiple queries uses distinct
answer wires as in the [lookup proof](../routing/five-thirds-audit.md#1-a-lookup-circuit-whose-inverse-works-on-failure-branches).
A constant number of additions, comparisons, products or divisions
per record costs $O(m L^2)$ by schoolbook arithmetic. Compute a
Boolean function into separate wires, XOR its output and run the
tape backwards. Where two canonical descriptions recover each
other, first XOR the new one from the old, then clear the old
by the inverse description. These are reversible circuits on all
strings even when the descriptions are bijective only on the
promise. Invalid branches get fixed bounded arithmetic defaults.
No comparison transcript survives a basis change.

## One open cell

With neighbors $R,S$, the valley is $(\kappa,s)$ with pending
bit $s$. Put $h=|R|-|\kappa|+s$ and $k=|S|-|\kappa|+s$. The peak
$T$ has $|T|-|S|=h$, $|T|-|R|=k$. Store these lengths across the
basis change and erase them from the output. In the reverse direction
compute them from $T$, restore $s$ as part of the inverse, and erase
them from the valley. No earlier or later hit is read.

Take V on the $R/\kappa$ side and H on $S/\kappa$. For the other
orientation exchange $R,S$ and $h,k$ in the interpretation of the wires.
The [mirror of the cell identity](two-dimensional.md#3-the-cell-identity-and-its-mirror)
interchanges the bra and ket of the real block permutation and
preserves the positive normalization. It gives the same matrix
entry with the same input and output basis conventions. This avoids
any tableau transposition at a cell. The star is **last** in the
ordered columns, consistent with the canonical signed shuffles.

For $h=0$ or $k=0$, $s=0$ and exactly one peak is possible. Replace
the canonical middle shape by its bitwise XOR with $R$ and $S$,
leaving the bit clear. This sends $R$ to $S$ when $h=0$, and $S$
to $R$ when $k=0$. Compute the branch mask from the preserved
lengths. The nonempty branch uses the following steps.

1. Represent shapes by maximal equal-row plateaus. The number of
   positive plateaus is at most $\sqrt{2N}$ by the staircase bound.
   Pad to $m=\max(\ell(R),\ell(S))$ rows and one extra row of $S$.
   Form the common refinement of the breakpoints for $R_i,S_i,S_{i+1}$.
   For $1\le i\le m$ write $x_i=S_i+1-i$, $y_i=R_i-i$ and include
   $x_{m+1}=-m$. On each refined interval classify $x_i=y_i$ as
   forced and $y_i=x_{i+1}$ as blocked. All of these are runs of
   consecutive contents, stored by endpoints. The two tie types
   are disjoint. Delete their paired labels. A free $y_i$ needs
   $S_i\ge R_i>S_{i+1}$ and hence a descent. There is just one more
   free $x$ than free $y$. Free $x$ positions are obtained by the
   complement of the forced and shifted blocked intervals.
   Consequently even materializing all free indices takes
   $O(1+\sqrt N)$ records. A sorted join of interval prefix lengths
   against public ranks implements this expansion. Row indices
   increase as contents decrease. Reverse the active lists or sort
   by **increasing** finite content, carrying the row indices with
   them. This is a Boolean change of description, before giving
   the subset its exterior meaning. Translate the finite labels to
   unsigned integers by a common offset and use a separate star
   code greater than every translated label.
2. Read $e_i=R_i-\kappa_i$ at free $y$ positions by the same joins.
   Keep exactly those with $e_i=1$, followed by the star if $s=1$.
   This gives an ordered list $P$ of degree $v=h-|F|$, where $F$
   is the set of forced contents. From $P$ and the controls recover
   $s$ by star membership and recover $\kappa$ by decrementing $R$
   on the forced rows and selected free rows. Refine at these
   interval boundaries and coalesce equal neighbors. Use this inverse
   to clear $\kappa,s$ before any mixing. The masks, ranks and
   temporary copies used to encode $P$ are gone.
3. Apply the input phase $(-1)^{[P<F]}$, where
   $[A<B]=\#\{(a,b)\in A\times B:a<b\}$ and the star is larger
   than every finite content. Invoke one strict star exterior
   transform on the free lists, preserving their degree. On its
   output $Q$ apply $(-1)^{[Q<F]}$. These are the two signs for
   moving the selected forced wires to the front in the
   [window determinant](exterior-lemma.md#2-free-blocked-and-forced-coordinates).
   The forced block is the identity. A sorted scan of endpoints and
   lengths evaluates the strict comparisons without enumerating $F$.
4. Increment $S$ on forced rows and on the free rows selected by $Q$
   to obtain $T$. Clear $Q$ from $T_i-S_i$ at the free positions.
   Clear the invariant geometry from $R,S$ and the two lengths from
   $T,R,S$. The former bit register is zero and can be reused.

In particular the two branches of a **quantum** hit bit interfere
during step 3. Leaving a copy of this bit, even just as the old
length of a strip, would change the channel. The only nonexact
operation in this encoding is the single exterior call.

## Moving the frontier

Let a rectangle have $r$ row runs and $q$ column runs. A literal
array of $r+q+1$ full shapes could use too much space. Store one
vertex and the $r+q$ strip increments of the frontier. The order
and direction of the edges are public at each step. Each increment
uses nonempty row intervals for H or column intervals for V, with
absolute coordinates, canonical order and a padded cap
$\min(H,1+\lceil\sqrt{2N}\rceil)$ at run length cap $H$.
This bound holds after a hit because $H$ bounds the full run.
An unchanged empty edge has its own slot. Unspent bits have distinct
public slots.

To move the stored vertex by one edge, add or subtract that
increment. In row coordinates split plateaus at the indicated rows,
adjust their lengths and coalesce. For column intervals first
transpose the compact shape by turning consecutive distinct row
lengths into column breakpoints and cumulative heights, then transpose
back. Both maps cost $O((1+\sqrt N)L^3)$. The opposite update erases
the preceding vertex. Two adjacent shapes likewise recover their
difference in the appropriate interval form by such a refinement.
For example an H difference can change only the first row of each
old plateau, including the first zero row. Thus no cost depends on
the number of boxes in a long strip.

At a crossing put the stored vertex at the middle of the valley.
Reconstruct its two neighbors by the incident increments, then
clear those increments from the three vertices. Execute the open
cell, encode the two new increments from the peak and its neighbors,
and clear the neighbors from the peak and the increments. The same
wires can follow the two runs in their new logical order. In the
adjoint the lengths of the two outgoing edges are precisely $h,k$.
The inverse cell reconstructs the pending bit. Neither direction
needs a control determined by a scan of the rest of the table.

Number vertices from the southwest starting at zero. In column
order the middle index of cell $(i,j)$ is $r-i+j$ with zero-based
indices. Consecutive rows move one step, and switching columns
moves at most $r$ steps. Including travel from and to a fixed
endpoint, total travel is $O(rq+r+q)$, also in reverse. Thus the
additional gates are $O((rq+r+q)(1+\sqrt N)L^3)$. If $r,q>0$ this
is within a constant times the per-cell charge. A publicly empty
axis needs no sweep. At the end the stored vertex can be cleared
against the preserved exterior endpoint. This uses
$O((1+\sqrt N)L^3)$ temporary qubits plus the increment arrays,
the unspent table, the exterior controls and one reusable local
circuit. In particular $l$ long virtual runs need only
$O(l(1+\sqrt N))$ records, even if the word they describe is much
longer. When $l\le1+\sqrt N$ this is $O(N)$.

## One mixed ribbon exchange

Fix the exterior endpoints implicitly by the two absolute lists
of changing boxes. In V-then-H order the union is a disjoint union
of ribbons with content intervals $[a_i,b_i]$. The
[ribbon proof](two-dimensional.md#5-exchanging-two-adjacent-signed-runs) shows that
consecutive contents within one component are related by a right
or up step. Each input interval contributes a straight path and
each link to the next interval at most one step. Sort by contents,
infer links from adjacent endpoints, and coalesce collinear
neighboring steps. Keep a starting box per component and these
maximal straight steps, **independent of the old division into
runs**. This needs $O(c_1+c_2)$ records. Coordinates of step
endpoints follow by segmented prefix sums of displacements.

Let $Q_0$ be the sources of up steps and $P_0$ their targets,
both stored as unions of intervals. In V-first order the vertical
boxes are $P_0\cup a_J$, selecting some low endpoints, and in
H-first order they are $Q_0\cup b_I$, selecting high endpoints.
The remaining boxes are horizontal in either case. A step segment
produces its whole source or target interval at once. Assigning the
chosen optional endpoints and coalescing the results by row or
column reconstructs both lists. Erase the original lists against
this inverse description. Preserve $h$, the vertical length, and
$v=h-|P_0|$. Apply, in sequence,

$$
 (-1)^{[Q_0<a_J]},\qquad
 \bigwedge^v A(x_i=b_i+1,\ y_i=a_i),\qquad
 (-1)^{\binom h2-\binom v2+[Q_0<P_0]+[b_I<P_0]} .
$$

The degree-$v$ map takes selected **labels** $a_J$ to $(b+1)_I$,
so subtract one before decoding the final high endpoints. All
phases are computed on the indicated side of the exterior map
and their scratch is cleared there. For strict pair counts, merge
starts and one-past ends of the two families. On a segment of
length $d$ covered by the right family, add $d$ times the number
of preceding left points and, if also covered by the left family,
$\binom d2$. Thus overlap of long intervals is handled without
expansion. Decode the new strips and erase geometry and lengths
from them. Reverse this circuit for H-first input. If either
actual length is zero simply exchange the logical order of the
two run records. The empty-branch mask is recoverable at exit.

### Transposing a same-sign encounter

When the panel algorithm transposes both bands to use the other
orientation, do so on the expanded word. Order the physical boxes
lexicographically by row and column. Map a word $w$ to its
transpose with the sign of its order relative to this fixed order.
A bitonic sort with distinct keys gives this sign by the parity of
the swaps, using the original positions to preserve the order of
padding. Reverse the sort after phasing and transpose the box
coordinates. Use the **inverse** of this map on return, with the
same original ordering convention. For each adjacent generator
the diagonal Young entry negates under content reversal, while
the off-diagonal entry is unchanged and its two orders have
opposite parity. This proves $J\rho(g)=\operatorname{sgn}(g)
\rho^t(g)J$ including forced pairs. Supply the additional sign
$(-1)^{ab}$ for a stable exchange of lengths $a,b$. Compression in
the transposed basis uses its own normalized signed vectors at
both ends. No phase of a single carrier need be guessed.

## Elementary signed-run conversion

Consider a remaining strip of $m$ boxes, with sign $\sigma=+1$ for
H and $-1$ for V. Replace every physical content $p$ by $\sigma p$
for the **mass** calculation only. In these coordinates the strip
is a union of separated consecutive intervals $[a_i,b_i]$.
Its last box is the right endpoint of one interval. Put
$x_i=b_i$, $y_i=a_i-1$. These are strictly square-interlacing
nodes since adjacent intervals have at least one missing integer
between them. The [last-box rule](routing.md#2-what-travels-with-a-run)
telescopes to

$$
 \Pr(i)=\frac{1}{m}(b_i-a_i+1)
     \prod_{j\ne i}\frac{b_i-a_j+1}{b_i-b_j}
       =\frac{\alpha_{x_i}^2}{m}.
$$

Indeed $\alpha^2$ is the residue of
$\prod_j(z-y_j)/\prod_j(z-x_j)$ at $x_i$. The sum of the residues
is $\sum_i(x_i-y_i)=m$ by expansion at infinity. Deleting the last
box simply shortens or removes this interval, so $c$ never grows.
Apply the phase $\sigma^{\#\{p:p>\sigma b_i\}}$ with $p$ the
**original** remaining contents. It counts exactly the inversions
whose second entry is the last letter. The selected box coordinates
are determined by the interval and are written in the output word.

Here are sufficient precision and storage rules for $h\ge1$.
Choose unsigned coordinate width $d=\lceil\log_2(2N+5)\rceil$
after a common translation, and put

$$
 \rho=\frac{\tau}{16(h+1)},\qquad
 b=\max\{8,\lceil\log_2(1/\rho)\rceil\},\qquad
 B=b+2d+4,\qquad
 R=2^{\lceil\log_2(\max(1,c))\rceil},\qquad
 \eta=\frac{\tau}{4(h+1)R}.
$$

* Compute all squared residues with the
  [integer moments](../compiler/exterior-resources.md#3-integer-moments-for-the-residue-masses)
  at capacity $\max(1,c)$, substituting the above $b,B$ into its
  truncation rule. Use literal zeros at padding. The absolute error
  is below $2^{-B}$ and positive masses are at least $2^{-2d}$,
  hence the relative error is at most $\rho/16$. For convenience
  use the looser $\rho$ below. After normalization each probability ratio
  is in $[(1-\rho)/(1+\rho),(1+\rho)/(1-\rho)]$. The normalized
  square-root vectors therefore differ in Euclidean norm by at most
  $4\rho$, by bounding the pointwise relative error and using
  $\sum_i\Pr(i)=1$.
* Sum the dyadics exactly on a complete binary tree with $R$ leaves.
  Use one prefix-controlled rotation for each internal node in
  public breadth-first order. A zero parent selects the identity
  and a single positive child uses an exact endpoint gate. Give
  each node error $\eta$ in operator norm. For positive children
  use the [integer probability rotation](../compiler/exterior-angle-compiler.md)
  with the left and parent masses as inputs and
  $p=\lceil\log_2(4/\eta)\rceil$ precision bits. The arithmetic
  contributes at most $1.5\cdot2^{-p}\le\eta/2$ in operator norm.
  Give each of the $p+1$ public increments synthesis error
  $\eta/(2(p+1))$.
  The controlled rotation uses a synthesized half rotation and
  its actual adjoint with the controlled-X pair, allocating half
  the contribution tolerance to each word. Projective phases
  cancel even on superposed controls. Prefix and angle predicates
  are exact Boolean controls. Undo arithmetic, tree and masses
  while the unchanged list is still present.
* Copy the selected box, erase the chosen index by membership in
  the current sorted list, and replace that list by the shortened
  one. Inserting the selected box reconstructs its predecessor,
  including the case of a singleton component. Thus the update
  retains no deletion history. Start with a working copy of the
  input strip and run $h$ iterations, masking empty iterations.
  Write the selected boxes last to first in public slots, with
  padding aligned at one end. A final stable compaction can move
  the padding. The exhausted working list is empty. The output
  word recovers the original strip by grouping coordinates, so
  that description also clears. Reverse on the signed sector for
  compression.

Immediately before each selection the remaining list is a basis
control and a fresh index starts clean. The ideal state-preparation
error bound thus holds on a superposition by orthogonality of the
lists. The subsequent reversible update preserves that bound.
The full error is at most $h(4\rho+R\eta)\le\tau/2$, by telescoping
on ideal prefixes. The inverse comparison on the ideal image
follows by applying the actual unitary adjoint to the forward
difference. This argument permits scratch reuse even though
the actual output can have small leakage.

All final masses and tree sums have $O(L)$ bits. The moment circuit
uses $O(L^2)$-bit intermediate words, $O((c+1)L^7)$ gates and
$O((c+1)L^5)$ live qubits by its word-operation and word-width bounds.
The $O(c+1)$ rotations each use $O(L^2)$ reversible arithmetic
gates and $O(L^5)$ gates including [synthesis](../compiler/exterior-resources.md#probability-rotations-and-synthesis). The
lookup and update use $O((c+1)L^3)$ gates. The same temporary wires
serve at every deletion, with permanent storage only for the
original list and the output word. A final sort of the $h$ slots
uses $O(hL^3)$ gates and temporary qubits. These estimates fit the
stated bounds, including when $c=1$ and the run is long.

## Checks and scope

The [reference](../../../experiments/local_circuits.py) implements the
star-last convention on the free nodes alone. The
[tests](../../../tests/test_local_circuits.py) compare both orientations
against minors with the forced wires retained, apply a whole moving
frontier and its adjoint to complex superpositions with empty slots,
and compare the residue-based signed deletion amplitudes with the
direct product law on words. The determinants and partitions are dense
small-instance oracles. These checks exercise the encodings and signs.
The resource estimates follow from the constructions above.
