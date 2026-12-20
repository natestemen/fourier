# A dense vertical list crossing an ordinary word

In the [balanced frame](ribbon-fuse.md#5-dense-vertical-list-against-an-arbitrary-word)
of height $R$ and width $W$, both $O(\sqrt b)$, take a list $A$
of $p=O(\sqrt b)$ vertical strips of lengths $h_j$, and any ordinary
word $B$ of length $n\le b$. Let $u\le b$ be a public cap on the
number of missing cells $\sum_j(R-h_j)$ in $A$. The two intervals
are consecutive and the frame encloses their union. Their physical
stable exchange has the proposed clean gate bound
$$
 \boxed{\widetilde O\left(b+
         \min\{bu,\ b^{5/4}u^{1/4}\}\right).}                \tag{1}
$$
This includes the signed interfaces when $B$ itself consists of
signed runs. The transpose and parity twist give a dense horizontal
list in the analogous frame. The hypotheses are the existing
mixed ribbon, controlled skew action, QFT, strip conversion and
time-cut circuits. Use bounded-arity gates, reversible sorting and
polylogarithmic precision as in [the grid bound](grid-fuse.md).
There is no indexed-memory oracle.

Use the first option through $u=b^{1/3}$. It is quasilinear at
polylogarithmic $u$. Above that threshold use §4, including the
[bounded-frame action](boxed.md) when $u<\sqrt b$. At $u=\sqrt b$
the resulting $\widetilde O(b^{11/8})$ improves on the
$\widetilde O(b^{59/40})$ [one-sided chunking bound](ribbon-fuse.md#5-dense-vertical-list-against-an-arbitrary-word)
and the intermediate $\widetilde O(b^{17/12})$ of §3.
At $u=\Theta(b)$ the cost remains $\widetilde O(b^{3/2})$.

## 1. Complementing every row preserves the exchange exactly

Use the signed convention of [the hole identity](ribbon-fuse.md#3-remove-forced-rows-and-exchange-the-holes).
Keep all $R$ rows, including unused or full rows. A chain
$\lambda^0,\ldots,\lambda^P$ of V runs maps to
$$
              (\lambda^j)^*_i=L+j-\lambda^j_{R+1-i},
              \qquad L\ge\lambda^0_1.
$$
The $j$th strip selects the omitted rows in reverse order and
has length $R-h_j$. Adding a uniform horizontal shift to all
rows does not affect any matrix here. The same exchange argument
applies without discarding any rows. For clarity, the net phase
in this full complement is always positive.

Indeed use decreasing row and then increasing column as the fixed
reference order of all cells. Changing reference order multiplies
both boundary signs by the same constant. Each V run is already
in decreasing row order in the increasing-content gauge. With
$m_{ij}$ the row incidence bits, inversions count
$\sum_{j<k,i<a}m_{ij}m_{ak}$. On the complementary chain use
$1-m_{R+1-i,j}$. Adding the two inversion counts modulo two gives
$$
 \binom P2\binom R2
 -\sum_{i,j}\big[(P-j)(i-1)+(j-1)(R-i)\big]m_{ij}
 +\sum_{j<k}h_jh_k-\sum_i\binom{\sum_jm_{ij}}2 .
$$
The coefficient of $i$ in brackets is $P-2j+1$. Thus the
only order-dependent term modulo two is
$(R+1)\sum_j(j-1)h_j$. An adjacent exchange of lengths $h,k$
changes it by $(R+1)(h+k)$, canceling the exponent
$(R+1)(h+k-R)$ in the hole identity. This proves the assertion
for arbitrary products of adjacent exchanges.

Represent $B$ as singleton V runs and complement the entire pair.
The new list $A^*$ has at most $u$ letters. The new word $B^*$
consists of $n$ strips of length $R-1$, represented by the single
omitted row in each strip. Keep the running uniform shift as a
counter. Do not write out $n(R-1)$ letters. The omitted rows,
reflected in $[1,R]$, are exactly the original ordinary letters.
At $u=0$ the complementary $A^*$ is empty and the exchange
changes only the layout. For positive $u$, expand $A^*$ at cost
$\widetilde O(b+u)$ by [signed preparation](../induction/strip-fast.md).
Its individual ordinary letters are singletons of either sign.
Compress it back after the complete exchange by equivariance.
The same transformation at the output restores the original
coordinates. All pairwise arguments below may be used in reverse.

### Transporting a grouped seed past another list

One additional property is needed when a **grouped** dual
list crosses a third list in §4. Its real carrier must still
be in the right sector when the complement is undone. The
character of the individual runs alone would not imply this.

For a grouped list let $\Omega$ be the sum of all transpositions
of its letters, restricted to the product of its V characters.
Under the complement identification, $\Omega^*$ equals $\Omega$
plus a scalar depending only on $R$ and the lengths. Indeed
the within-run terms on both sides are scalars
$-\binom h2$. The cross sum $C_{hk}$ of all transpositions
between two runs preserves the signed space because it
commutes with the internal subgroups. Move those two runs
next to one another by the phase-free exchanges just proved.
For an adjacent pair,
$$
                   C^*_{R-h,R-k}=C_{hk}+(R-h-k)I.
$$

To check the sign, transpose the pair and twist by sign, so
the two characters become positive and the cross sum changes
sign. In the [binary embedding](square-batch.md#1-a-single-spin-rotation-exchanges-both-runs)
write $E$ for the sum raising one zero bit to a one. The
coordinates of weight $h$ describe first-run length $h$.
On this weight space, in the transposed gauge,
$$
             E^\dagger E=kI-C_{hk},\qquad
             EE^\dagger=hI-C_{hk}.
$$
For the first product a bit raised and then lowered gives
$k$ choices. Changing two different bits swaps a member
and a nonmember of the reference subset, giving the positive
transposed cross sum. Reversing the order gives the second
formula. The free-site generator of that embedding is
$E+E^\dagger$. Complementing reflects the contents and flips
all free bits. Its matrix is unchanged and the two weight
directions interchange, since $h$ becomes $R-h$. Thus the
complementary first product is the original second product,
giving the shift $(R-k)-h$. The transpose gauges on each
fixed weight differ, under complement, by a scalar by the
inversion computation above. They cancel in the products.
This also covers zero or full runs.

Now suppose the real run lengths are the column lengths
of a partition $\lambda$, with possible zero padding.
Every constituent $\nu$ on the signed space is dominated by
$\lambda$. By vertical Pieri its first $j$ rows contain at
most $\sum_i\min(j,h_i)$ cells. Equality at every $j$ forces
each strip to occupy its initial rows, so the $\lambda$
character line is unique inside each copy and is the
column-reading seed. The eigenvalue of $\Omega$ on $[\nu]$
is its sum of contents, by summing the Young–Jucys–Murphy
elements. This is strictly maximized at $\lambda$ among the
dominated shapes, since each upward box transfer increases
the content sum. The seed in an arbitrary sum of copies is
therefore characterized by the $\lambda$ eigenvalue on this
signed space. In the grouped complementary coordinates the
same criterion uses $\Omega^*$ with its fixed scalar shift.
Every stable crossing in those coordinates transports both
the internal run characters and $\Omega^*$. Consequently on
returning to the real coordinates the prescribed carrier
and index survive, even when the endpoints have changed.
No measurement or circuit for $\Omega$ is required.

## 2. Crossing one sparse letter by square time cuts

Take the direction $B^*$ then a single letter, moving the
letter left. The opposite direction uses the adjoint. Subtract
one from *every* row for each dense strip traversed in reading
a path. A dense strip now removes one box, the omitted row.
A sparse letter adds a box. Translate every row up in length by
a common $n+1$ if needed so all intermediate shapes have $R$
positive rows. This translation uses only a counter.

### Local rule and gauge

At a crossing let the physical two-step boundary be
$\lambda\to\mu$. With distinct omitted and added rows, the union
has one empty row, one doubled row and a single cell in every
other row. Both decompositions are forced and the coefficient
is $+1$. At a collision $\mu=\lambda+(1^R)$, list the plateaus
of $\lambda$ bottom to top. Write $l_j,H_j$ for the lowest
and highest content added in plateau $j$. The matrix from an
omitted row $s$ (bottom of plateau $j$) to the new added row
$r$ (top of plateau $i$) is
$$
              (-1)^{r+s} B_{ij},\qquad
          B=\operatorname{Cauchy}(H+1,l),                    \tag{2}
$$
with positive residue factors and the signed denominators of
the [mixed ribbon formula](../induction/routing.md#local-cost-of-a-mixed-exchange).

Here are details of the signs. Let $c$ count ribbon components,
$a$ count upward steps and $v=R-1-a$ count optional vertical
endpoints. For all optional endpoints selected the exponent
from the mixed formula, before subtracting omissions, is
$$
       \binom{R-1}2-\binom v2+\binom{a+1}2+a(c-1).
$$
Indeed the low-to-high count between upward sources and targets
is $\binom{a+1}2$, and each upward step contributes one comparison
for each other component. A detour has one horizontal step,
$v=c$, and an even exponent. The full determinant is positive
by strict interlacing and orthogonality (continuously shrink
the gaps $x_i-y_i$ to zero). At a collision $v=c-1$ and the
exponent is $a$ modulo two. Omitting high endpoint $i$ and low
endpoint $j$ changes it by
$\sum_{k>i}a_k+\sum_{k<j}a_k$ with $a_k$ upward steps in
component $k$. The complementary cofactor contributes $i+j$.
Since $r=1+\sum_{k>i}(a_k+1)$ and
$s=R-\sum_{k<j}(a_k+1)$, the resulting parity is $r+s$.
This proves (2). On a detour the omitted row does not change.
Hence apply $(-1)^{\text{sum of omitted rows}}$ on both input
and output and use the bare Cauchy matrix throughout.

### Compiling the column

After subtracting the shifts the two-step crossing is exactly
the old-box case of [the open singleton column](grid-fuse.md#4-an-open-singleton-crossing-for-very-short-axes)
with no star. At a vertex shape $D$ of height $R$ the Cauchy
variables are its addable contents **within** $R$ rows and
all removable contents. Subtracting one from $H+1,l$ in (2)
gives these sets up to the common translation. In the
[time-cut notation](../induction/time-cuts.md), use
$$
                    f_D^{\rm sq}(z)=(z+R)f_D(z).
$$
This cancels the extra addable pole below the last row.
The residues $\alpha_x^2$ multiply by $x+R$ and
$\beta_y^2$ divide by $y+R$. All such factors are positive
and polynomially bounded in both directions. Ratios for
advancing by a word are unchanged, since $R$ is fixed.

For each external input use the column at the first collision
after initial unit detours. If the short box misses the entire
word, it passes through directly. The remaining columns are
exactly those reached by internal first-occurrence swaps.
Use the time-cut recursion on the skew word, marking the
$O(R)$ initial corners as well as the $n$ letters at the
root. The root transform is the square one-particle circuit.
The local order and log updates, moment approximation, nested
frames, crossing swaps and terminal bijection use only the
same ratios, polynomial residue bounds and orthonormal
columns. Omit the star and the pole at $-R$ everywhere,
including root marks. The positive translation ensures that
the bottom removable box is present throughout. There are
$\widetilde O(R+n)$ gates and local workspace per crossing,
even though writing out all translated cells could take
$\Theta(Rn)$. Positions convert to contents and back by
ranks along each row and diagonal against the fixed endpoint
using sorted joins. This also recovers the omitted-row phases.

Repeat for the $u$ sparse slots in stable order, masking the
unused ones. Scanning the entire old word, current endpoint
and sparse list per call fits $\widetilde O(b)$.
This proves the first option in (1).

## 3. Switching between the two mixed orientations

For an intermediate bound use chunks of $B$ of capacity
$m=\lceil(bu^2)^{1/3}\rceil$, with $1\le u\le b$.
Thus $u\le m\le O(b)$. Move the original $A$ past these chunks
in stable order, finishing each chunk in the original coordinates.
Analyze a single encounter.

In complementary coordinates extract and save the carrier of
the $\le u$ ordinary letters of $A^*$. Its shape has width
at most $p$. Indeed the signed chain before expansion is in
the product of $p$ column characters, so repeated vertical
Pieri adds at most one cell per row per strip. Independently
save the carrier of the $m$ ordinary **original** $B$ letters.
Its width is at most $W$ and height at most $R$. To see the
width bound, a larger first row would yield a trivial constituent
on $W+1$ letters by branching. No horizontal strip of this length
fits the frame. The height argument uses sign. These actions
can coexist on the canonical path of sparse letters and
single omitted rows. An $A^*$ interval acts on its ordinary
skew letters. A $B$ interval acts on the ordinary word obtained
by reflecting its omitted rows and undoing the uniform shifts.
Both fix the endpoints of their individual intervals.

Use [complete row bands](band-grid.md#1-why-complete-rows-are-useful)
on each saved carrier. On $A^*$ keep each band in a vertical
seed between encounters, with at most $p$ runs per band.
On $B$ keep ordinary indices, represented as the hole sequence.
At an adjacent pair of bands the following two coordinate choices
give the **same physical map**.

1. Complement just this pair of V lists. The $A^*$ band
   becomes a physical V list and the holes become the singletons
   of the original real band. Turn the latter into its horizontal
   seed, cross by mixed ribbons, restore its index and complement
   back. The number of real mixed pairs at dyadic row scales
   $v,v'$ is at most $(u/v)v'$.
2. Start with the same local complement. Turn the ordinary
   real band into its **vertical** seed. Complement the two V
   lists again, this time with the real band grouped into
   its $\le W$ strips. The sparse band is again in its vertical
   seed. Turn just that sparse band to horizontal, cross the
   newly grouped complementary real strips by mixed ribbons
   and undo the sparse turn. Complement back, undo the real
   turn and return to the canonical coordinates. The number
   of mixed pairs is at most $v(m/v')$.

In both cases §1 justifies each complementary change of the
exchange. The stable permutation intertwines the action inside
a transported band. Thus a turn can be undone on the new
side with the same index even though the local endpoints
changed. More explicitly, the physical mixed map in step 1
is equivariant for the ordinary $B$ carrier, and its complementary
description is equivariant for the $A^*$ carrier. Grouping a V
seed changes its number of steps, so the physical shape after
the group can differ by a uniform row shift when one toggles
descriptions. That shift cancels in the content differences
of any following band. Use the same local outer shapes in
the inverse encoding and return to singleton holes before the
next pair. No permutation of the individual letters inside a
band is implemented by a classical relabeling.

### Area and register bounds

These changes do not require ordinary actions in area $Rb$.
At the canonical cuts each sparse band, when turned to its
V seed, adds at most $p$ cells per row. There are $O(\log b)$
such bands. The fixed outer difference after subtracting the
uniform $B^*$ shift of one per real letter is bounded in each
row by $O(W+p)$ in absolute value, by the original frame.
Consequently the total number of holes in each row across all
real bands is $O(W+p\log(2b))$. This bounds every prefix too.
Every shape after subtracting its accumulated uniform shift
has row spread $O(\sqrt b\log(2b))$. When grouping a real
vertical seed or locally toggling a sparse vertical seed
there are at most $W$ or $p$ new strips respectively, so the
same bound covers the temporary shapes. A turn on an ordinary
subword preserves its endpoints. All its intermediate tableaux
lie between them. Translate each local ordinary interval to
nonnegative lengths by a common horizontal shift. Its ambient
area for the controlled actions is $\widetilde O(b)$.

Only the omitted row per real singleton is stored. Before
complementing a pair compute its endpoints from prefix counts
and shift counters, and clear them against the restored outer
data. The two grouped incidence tables have at most
$O(R(W+p))=O(b)$ entries. The physical real word, sparse
letters, shifts and sorted joins also fit $\widetilde O(b)$
per pair. There is no loop over possible coherent lengths.
Pad each seed by empty runs up to the smaller of its public
dyadic and frame caps. Their full complementary columns count
toward the frame charge even if the original run was empty.

### Gate count

Use the cheaper of the two public products. The mixed pairs
number at most $\sqrt{um}$, each with $\widetilde O(\sqrt b)$
intervals. The carrier saves, turns and restorations use a
bounded number per band pair of [controlled skew actions](skew-uniform.md#10-binary-refinement-of-the-rounded-endpoint)
and full transforms, charging
$\widetilde O(b^{1/4}m^{5/4}+m^{3/2})$.
All expansions use the quasilinear strip circuit. There are
polylogarithmically many band pairs per encounter, and $O(b/m)$
encounters. Even scanning the full input per encounter gives
$$
 \widetilde O\left(\frac bm
         (b+\sqrt{bum}+b^{1/4}m^{5/4})\right).
$$
This intermediate bound applies when $u\ge b^{2/5}$. In that
range $um\ge b$, so even the full scans fit the mixed-pair
charge. Substituting $m$ gives $\widetilde O(b^{4/3}u^{1/6})$.
Use inverse-polynomial
shares of the clean error for the local circuits and telescope
on ideal prefixes. The two alternatives introduce no recursive
call on the large complementary word.

[Small checks](../../../tests/test_single_hole.py) compare both
mixed orientations with true skew Young actions on the input
signed subspace. They also compare the complete time-cut sweep,
including both boundary phases, with literal adjacent exchanges.
These are matrix checks, separate from the gate estimates.

## 4. Rounding the physical exchange as well

Put $K=\sqrt b$. For $K\le u\le b$ a further option is
$$
              \widetilde O(b^{5/4}u^{1/4}).                 \tag{3}
$$
At $u=K$ the exponent is $11/8$ in $b$.
Use §3 with $m=u$. We also analyze $m=K$ for
$K^{2/3}\le u<K$ under an additional action bound below.
Round public caps up to integers throughout. The improvement
comes from an extra signed list that visits *both* real bands.
Here the entire virtual insertion is a permutation identity.
No pending matches are needed.

### Order of operations

At one adjacent pair let $X$ be the sparse complementary band
and $Y$ the band represented by a sequence of omitted rows.
In the dual description, prepend a fixed chain $T$ from a
rounded partition to the actual base of $X,Y$. Run the stable
physical permutations
$$
 T X Y \longrightarrow X Y T \longrightarrow Y X T
                         \longrightarrow T Y X .
$$
This fixes all virtual letters pointwise, so it restores the
entire seed and gives the requested stable exchange on $X,Y$.
Keep the original base as a control recoverable from the output.
The following two implementations choose the **same** less
expensive central orientation of §3.

* With horizontal $T$, start with $X$ in its vertical seed.
  **Before** attaching $T$, put the original real band into
  its V seed, so $Y$ consists of the grouped complementary
  V strips. This change of representation is performed by
  the complementary maps and ordinary turn in §3. Leave
  both bands grouped throughout the five exchanges involving
  the three lists, undoing the grouping only on the restored
  outer boundary. Both passages of $T$ use only mixed ribbons.
  At the center either turn $X$ to horizontal, cross and
  restore it, or complement $X,Y$ together, turn the original
  real band to horizontal, cross and restore it, and complement
  back. The virtual list is a spectator there.
* With vertical $T$, keep $Y$ as individual omissions.
  When passing $X$, turn $X$ alone to horizontal, cross and
  restore it. When passing $Y$, complement **only** $T,Y$,
  obtaining a vertical list and the ordinary real band. Turn
  that real band to horizontal, cross and restore it, and
  undo the local complement. This implements the exact exchange
  with all $R-1$ letters of each dense step by §1. The center
  uses the canonical band-pair algorithm of §3.

In the first option the physical degree of $Y$ is fixed at
the grouped degree for the entire permutation identity.
The $\Omega^*$ argument of §1 ensures that even after
moving $T$ past $Y$ the central exchange can uncomplement
the pair and use the real carrier's prescribed vertical seed.
There is no claim that a separate exchange with horizontal
$T$ commutes with regrouping the holes. In the second option
the canonical $Y$ is used for the entire identity. Real turns
inside its virtual crossings are legitimate because
complementing the two V lists gives the ordinary exchange
on the real letters. It intertwines that band action at
the old and new positions. Likewise the unmodified dual
permutation intertwines the sparse letter action. Thus at
every subsequent turn both participating carriers still
have the prescribed indices, with arbitrary multiplicities.

### Corner and interval counts

Use the [binary auxiliary list](grid-fuse.md#2-corner-costs-along-the-virtual-chain)
at the dual base, after removing a common horizontal shift
if necessary. Original row spread is $\widetilde O(\sqrt b)$
by §3. Round column heights for horizontal $T$, row lengths
for vertical $T$. The chain introduces at most $O(\sqrt b)$
strips with the parameters below. Denote its fixed shapes
by $\Lambda_i$.

At each virtual index $i$, crossing all or part of $X$
adds at most $u$ cells. Crossing $j$ grouped strips of $Y$
adds $j$ to every row except for at most $m$ omissions
in total. Thus each moving vertex is within $O(m)$ edits
of $\Lambda_i$ up to a uniform translation. For the
vertical-$T$ exchange with $Y$ work in the local physical
complement. At fixed $i$ this reverses and negates the rows
and adds a uniform shift. Passing $Y$ there adds at most $m$
ordinary cells. Converting back preserves the edit estimate
up to translation. The same estimates apply to the returning
crossings by starting at the exact restored seed and undoing
the last part of the permutation identity. At the center
both real lists have total displacement $O(m)$ from the
rounded base modulo translations. Any local complement,
including a reflected rounded reference, preserves plateau
counts. The total distance argument applies to the mixed
crossings on their signed lists. The extractions inside a
turn are still charged at ambient area $\widetilde O(b)$.

Put $x=v/\sqrt u$, $y=v'/\sqrt m$ and
$z=\min(x/y,y/x)$. The central mixed count is at most
$\sqrt{um}\,z$. The two choices of $T$ allow either two
vertical counts or two horizontal counts on its passes,
so the smaller real run sum is at most
$$
 \min(\sqrt u\,x+\sqrt m\,y,
      \sqrt u/x+\sqrt m/y)\le 2\sqrt{m/z}.
$$
Use the public target $Q=\sqrt K\,m u^{1/4}$ per band pair.
For $z\le\sqrt{m/K}\,u^{-1/4}$ omit $T$. The direct §3
mixed charge $K\sqrt{um}\,z$ already fits $Q$. Otherwise
take $G$ a power of two comparable to $\sqrt u\,z$,
at least two. In this branch
$1\lesssim\sqrt{m/K}\,u^{1/4}\le G\lesssim K$.

Every reference at binary level $t=G/2,\ldots,1$ has
$\widetilde O(1+K/t)$ plateaus. Here the clipped base has
**both** side lengths $\widetilde O(K)$, so there is no
separate charge for exceptional tall columns or wide rows.
At the rounded endpoint use $t=G$. On a plateau with $d$
distinct resulting heights at least $\lfloor d^2/4\rfloor$
edits were made. The [plateau argument](grid-fuse.md#2-corner-costs-along-the-virtual-chain)
therefore gives the capacities
$$
 C_t=\widetilde O\left(K/t+\sqrt{mK/t}\right),\qquad
 C_G=\widetilde O\left(\sqrt{mK/G}\right).
$$
A uniform translation changes the positive plateau count by
at most one. Reflections preserve the multiplicities of the
plateau values. These bounds apply equally to both virtual
orientations and both choices at the center. Since $m\ge K$,
$$
 \sum_{t<G}t C_t=\widetilde O(K+\sqrt{mKG})
                 =\widetilde O(\sqrt{mKG}).
$$
Consequently the center costs
$\widetilde O(C_G\sqrt{um}\,z)=\widetilde O(Q\sqrt z)$,
and the two passages cost
$\widetilde O(\sqrt{m/z}\sqrt{mKG})=\widetilde O(Q)$.
During the passes keep the per-level strip intervals and
transfer the moving run between adjacent capacities as in
[the local schedule](grid-fuse.md#2-corner-costs-along-the-virtual-chain).
A complete scan of the $O(KG)$ virtual incidences, even for
each local change to the complementary description, fits $Q$
since $\sqrt K\,u^{1/4}\le m$. There are only constantly
many changes per pair, outside the individual mixed cells.

### Local access without a scan of the full word

The $O(b)$ scan per encounter used for simplicity in §3
would spoil (3) at its lower end. Use the following layout.

* Convert the original $A$ once to its omitted rows and
  lengths. Expand a signed $B$ once into ordinary letters.
  Keep the $B$ chunks in public consecutive banks, with
  padding controlled by the total length. Each encounter
  touches only one bank, the $O(p+u)$ moving records of $A$
  and $O(R)$ endpoint rows. No physical shift through the
  other chunks is needed. A final sorted join puts the
  banks in output order.
* For the order $A B_i$ let $L$ be the current base.
  Compute the far endpoint $M$ by adding $p$ to every
  row of $L$, subtracting its omission count and adding
  the row histogram of $B_i$. Both endpoints are invariant
  during the encounter. After crossing, the next base $L'$
  is $M$ minus the new increments of $A$. Erase $L$ using
  $L'$ and the new $B_i$ increments, and erase $M$ against
  $L'$ and the new $A$. The last base is recovered from
  the fixed outer endpoint and outgoing $A$. The reverse
  order uses the inverse layout. These computations use
  $\widetilde O(K+m)$ gates per encounter.
* At each band boundary keep the canonical real and sparse
  data by at most $m+u$ letters, with run sizes and shift
  counters. A V list in the other description can be
  specified by its **omitted** rows with the same capacity.
  Complementing exchanges omissions with selections and
  reverses their row names. Sort by run and row, generating
  two ends per occupied row and the two frame ends per run.
  Coalescing gives all bands of consecutive selected or
  omitted rows in $\widetilde O(K+m)$ work. An empty run
  in one description is a full column in the other, still
  determined by its run slot alone. Absolute row and column
  coordinates for short words follow from sorted ranks and
  the local endpoint. Ordinary expansions, extractions and
  restorations are applied only on the short side of such
  an encoding, never on the implicit $R-1$ letters per hole.
* Materialize a list of geometric intervals only when it
  participates in mixed crossings. Initialize the predecessor
  shape from the local endpoint. In a V run, merge the
  coalesced row ranges with the predecessor's plateaus to
  obtain the column intervals and the next shape. For H use
  its transpose. The two compact shapes bound the number
  of changes in their difference, including the start and end
  of every range. A sorted join packs all run data into
  these public capacities. In the direct case, charge $O(K)$
  per run up to logs. At the rounded center charge
  $\widetilde O(C_G)$ per run. Both real lists here fit their
  mixed product, since each count has at least one public
  slot. At the outer ends of virtual passes even $O(K)$ per
  moving run fits the sum of level charges. Reverse these
  conversions from the outgoing lists. No $R$-row scan is
  charged per dormant column or per central ribbon.
  All overflows outside ideal support may be retained on
  scratch as in the binary sweep.

The nonrecursive work per band pair thus fits
$\widetilde O(Q)$ including the $\widetilde O(K+m)$
bookkeeping. There are only polylogarithmically many pairs
per chunk, with no recursion inside these bookkeeping steps.

### Real carrier calls and total charge

At $m=u\ge K$, the §3 real extractions, turns and
restorations cost $\widetilde O(b^{1/4}m^{5/4}+m^{3/2})
=\widetilde O(Q)$ by the general short action. Multiplication
by $O(b/m)$ encounters gives (3) since
$(b/m)Q=b^{5/4}u^{1/4}$. The initial and final $O(b)$ scans
fit. The clean precision prescription of §3 still applies.

For $K^{2/3}\le u<K$ take $m=\lceil K\rceil$.
Under the [bounded-frame short action](boxed.md) of cost
$\widetilde O(K^{1/3}m^{4/3})$, the same bound (3) follows.
The *real* subwords meet its side limits up to logarithms by
§3, also during the new crossings because the virtual chain
adds only $O(K)$ rows or columns after removing uniform shifts.
Padding an ordinary interval to length $m=O(K)$ can add at
most $O(K)$ more to the width. These action calls and the
size-$m$ transforms cost $\widetilde O(K^{5/3})$, within
$Q=K^{3/2}u^{1/4}$ at exactly the stated threshold. The
$u\ge K$ bound has no dependence on this extra hypothesis.

The [virtual exchange checks](../../../tests/test_single_hole.py)
use both signs of $T$ with both central orientations and compare
the complete output with a literal adjacent-generator product.
All virtual paths are retained when testing restoration.
