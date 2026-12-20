# Short permutations and open grids inside a square frame

Let $K\ge 2$. In this note the physical width and height each
have a public $O(K)$ cap. A common translation of a skew interval
is allowed. Use the bounded-arity gate and clean error conventions
of the [staircase circuit](slab-free.md). The following bounds are
analytic and depend on the same Fourier and local circuit proposals.

| Operation | Proposed gates |
| --- | --- |
| Any supplied permutation of $b\le K^2$ consecutive skew letters in the frame | $\widetilde O(\min(b^2,K^{1/3}b^{4/3}))$ |
| Open growth, with axis lengths $J\le H\le K^2$ and a terminal shape in the frame | $\widetilde O(K^2+K^{1/2}H J^{1/4})$ |

The second circuit also has the independent
[one-letter option](grid-fuse.md#4-an-open-singleton-crossing-for-very-short-axes)
$\widetilde O(K^2+HJ)$. Both accept superpositions and support
the adjoint on the ideal image. Tildes allow fixed powers of
$\log((K+2)/\epsilon)$, with additional coordinate bits if a
translation is needed.

At $b=K$ the first charge drops from $K^{7/4}$ to $K^{5/3}$.
At $J=H=K^{3/2}$ the grid charge drops from $K^{29/12}$ to
$K^{19/8}$. For $H=K^2$ the fractional saving in $J/K^2$ has
power $1/4$, up from $1/5$. These statements compare with the
[area-only action](skew-uniform.md#10-binary-refinement-of-the-rounded-endpoint)
and [area-only open grid](grid-fuse.md), up to logarithms.
The frame constraint is stronger than an area bound. In particular
both new bounds still have cost $K^3$ at full lengths $K^2$.

## 1. Rounding a bounded side

Apply the [binary auxiliary chain](skew-uniform.md#10-binary-refinement-of-the-rounded-endpoint)
to either row lengths or column heights, with initial rounding to
a multiple of a power of two $G\le O(K)$. Restore the digits by
$t$ strips at level $t=G/2,G/4,\ldots,1$. Each reference shape
at that level has $O(1+K/t)$ plateaus, **including all outliers**
and the zero tail. Indeed its lengths are the old multiples of
$2t$ with that level's common offset added to an initial segment
of each plateau. Include $t=G$ for the initial coarse shape.
With at most $O(m)$ changes of individual cells in either direction
the corner cap can be taken to be a constant times
$$
      C_t=K/t+\sqrt{mK/t},\qquad
      \sum_{t<G} t C_t=\widetilde O(K+\sqrt{mKG}).                \tag{1}
$$
In each old plateau $d$ different values require at least
$\lfloor d^2/4\rfloor$ edits. Sum by Cauchy–Schwarz. Neighboring
caps are comparable. Use the same local-slot storage with a
moving vertex as in the [compressed sweep](grid-fuse.md#2-corner-costs-along-the-virtual-chain).
Initialization scans the $O(K)$-record original endpoint once
per binary level, then replicates the plateau data at the
prescribed shifts. No iteration over the area of a virtual strip
is needed.

## 2. Controlled action with no loss of the frame constraint

Use the [primary and two secondary panels](slab-free.md#3-stable-exchange-with-at-most-three-batches-per-chunk)
and the [two bisections](../induction/routing.md#4-reversible-routing-controls-in-near-linear-size).
At $b\le\sqrt K$ use adjacent generators directly. Otherwise set
$$
                 Z=(Kb)^{1/3},\qquad G=2^{\lceil\log_2 Z\rceil}.
$$
We have $\sqrt b\le Z\le b$, $K\le Z^2$ and $Z\le K$.
Use exactly the low, high and middle key tests at threshold $Z$,
cutting extreme runs into pieces of length at most $\lceil Z\rceil$.
All mixed primary exchanges together cost $\widetilde O_M(bZ)$
by the run-pair volume estimate. Apply the rounded suffix
conjugation at each of the two like-sign exchanges, using the
binary chain above, the pending phase and transpose rule unchanged.

In each sweep, at index $i$ of the virtual suffix every exposed
shape differs from its prescribed reference by at most $b$
deletions. This is the [reverse column induction](skew-uniform.md#102-coherent-support-through-the-sweep)
applied from the prescribed virtual output. It holds after the
active action as well, by exact restoration of that output.
Consequently the cost per real piece over **all** virtual strips
is $\widetilde O(K+\sqrt{bKZ})=\widetilde O(Z^2)$ by (1).
There are $O(b/Z)$ pieces. At the active cut the cap is
$O(K/Z+\sqrt{bK/Z})=O(Z)$ throughout every active ordering.
Thus each ordinary secondary panel costs $\widetilde O_M(bZ)$
apart from children. This includes its moving data, all strip
conversions and both directions of the cut maps. The initial
$O(K)$ endpoint work fits since $bZ\ge K$. The real outer shape,
all virtual references and the active subshapes stay in the same
frame before padding, including after transposing back.

**Padding.** Appending a whole row of dummy letters can violate
the side bound. Instead, for a subcall of capacity $v$ on a skew
interval $\mu/\kappa$ with $e\le v$ real cells, put
$h=\lceil\sqrt v\rceil$, $W=\mu_1$ (zero if empty) and choose
a partition $\delta$ of $v-e$ filling successive rows of an
$h$-square, padded to $h$ parts. Use endpoints
$$
     \widehat\kappa=(W^h,\kappa),\qquad
     \widehat\mu=(W+\delta_1,\ldots,W+\delta_h,\mu).
$$
Translate the real cells down by $h$ and append the row word of
the upper-right dummy diagram. This is a legal skew word. Its
real contents have undergone a common shift, so each adjacent
generator on them is unchanged. The supplied permutation fixes
the added letters. Regardless of the internal routing, its full
action restores those letters exactly and they erase against the
invariant real cell set. If the frame was translated, first
normalize the minimum occupied row and column to one, recording
the offsets for the inverse. The [gap completion](skew-uniform.md#92-a-rounded-endpoint-and-all-possible-active-subshapes)
gives endpoints from the real cells alone. Use empty endpoints
when $e=0$. Computing $W$ needs only the maximum normalized
column. All padding work fits
$\widetilde O(v)$ by sorting. Either side grows by at most $h$.
Every nested padding is on a child of at most half the previous
capacity, apart from possible initial padding. Hence the cumulative
increase along a branch is $O(\sqrt b)=O(K)$. Use one fixed
enlarged side cap for every level. A sibling sees no extension.

**Recursion.** Take the fixed $M=2^{70}$ from the staircase proof.
Use weights $K^{1/3}b^{4/3}$ for actions, $1/20$ of this for gathers
and $1/100$ for panels. Charge external Fourier children directly
at $\widetilde O(v^{3/2})$, which fits
$\widetilde O(K^{1/3}v^{4/3})$ at $v\le K^2$. These use the
prior unrestricted construction, with no dependence on this result.
At each turn $\sum_{r\ge1}\lfloor w/r\rfloor^{4/3}\le4w^{4/3}$
for chunk capacity $w=\lfloor b/M\rfloor$. Four extractions
and at most three turns of two extractions per rank give at most
$4+3\cdot2\cdot4=28$ child units per chunk per child type.
Charge all three panels. In each, the chunk count $c$ satisfies
$cw\le b+2w$ by rounding both sides separately. The action child fraction in panel
units is bounded by
$$
         100\cdot3\cdot28(1+2/M)M^{-1/3}<1/4 .
$$
The Fourier child total is absorbed in the local budget by
the same sum. The gather and action bisections use at most
$0.51^{1/3}+1/10<1$ of their weights above the fixed base.
Use direct adjacent routes below that base. This proves the
claimed action charge including control processing and recursive
multiplicity. As in the staircase proof the sum of weights
controls the number of error shares. The extra padding and
changes of layout are exact reversible operations.

## 3. A quarter power for the open grid

Use [the active carrier and two virtual exchanges](grid-fuse.md#1-turn-only-the-real-word-at-a-virtual-exchange).
The open input can be signed or in sparse singleton coordinates
with $O(K^2)$ records. The required frame promise is on the
**true southeast shape** $T$ of the whole output, on the ideal
state. It need not be a supplied label. For example this holds
on the whole signed space if the northeast width, southwest
height and both signed run counts are $O(K)$. From the northeast
to $T$ every V run increases width by at most one, and from
the southwest each H run increases height by at most one.

To justify using that promise in the modified circuit, start at
the true output and undo any remaining singleton rectangle.
Every introduced vertex is a subdiagram of the neighbors.
At a common-reach band pull any prior carrier change **forward**
through the remaining rectangle. By the cut intertwiner this is
the same group algebra operation on an interval of the output
word. It fixes $T$, including on a branch with saved indices.
This applies on both axes simultaneously. Thus every real
vertex before and after each band pair is in the frame. In
particular the invariant endpoints used to set up that pair's
virtual attachments are bounded in both dimensions. This
argument does not require that all components of the untransformed
matching would individually have this property. During a virtual
operation use the distance bound (1) from the actual reference,
without assuming that arbitrary auxiliary shapes still fit the
original box.

If $H<K$ pad the two public caps to $K$. For $J<K^{2/3}$ the
one-letter option suffices, as $J\le\sqrt K J^{1/4}$. Otherwise
take $m=\max(J,K)$, process long chunks of size $m$ against the
short list and use the [moving short frontier](open-round.md#6-an-alternative-bound-for-unequal-axes).
The conversion, layout and endpoint work is as in
[the area-only construction](grid-fuse.md#3-choosing-the-orientation-and-chunk-size).
The target per encounter is $m\sqrt K J^{1/4}$. If $m=J$ the
area-only extraction cost $K^{1/2}m^{5/4}$ fits. For $m=K>J$
use §2, with charge $K^{5/3}\le m\sqrt K J^{1/4}$ for each
extraction. The ordinary actions in the **virtual swaps** also
qualify. On the first swap turn the active real word at the
position where its original endpoints are fixed. After crossing
the auxiliary chain its new endpoints are on the cut of the
enlarged growth rectangle. More explicitly, all shapes along
that real word are subdiagrams of the fixed northeast endpoint
of the original pair in the horizontal attachment, since the
input word grows to that endpoint through the remaining virtual
strips. On the final swap they are subdiagrams of the true
pair output peak, by running backwards from the restored output.
The transposed argument covers vertical attachments. Hence an
active extraction never needs to act in a frame enlarged by the
total number of virtual letters.

For a band pair use $x=v/\sqrt m$, $y=v'/\sqrt J$ and
$z=\min(x/y,y/x)>0$ at dyadic row scales $v,v'$. The choices of
orientation from the area-only construction give at most
$\sqrt{mJ}\,z$ central pairs and $2\sqrt{m/z}$ real runs crossing
the virtual chain, counting one pass. If
$z\le\sqrt{m/K}\,J^{-1/4}$, skip rounding. The direct mixed
charge $K\sqrt{mJ}\,z$ fits. Otherwise take $G$ the next power of
two at least $\sqrt J\,z$, which is greater than one and at
most $2K$. At the coarse cut (1) gives
$C_G=O(\sqrt{mK/G})$ since $m\ge K$. Thus the two charges are
$$
 \begin{aligned}
  C_G\sqrt{mJ}\,z&=O(m\sqrt K J^{1/4}\sqrt z),\\
  (K+\sqrt{mKG})\sqrt{m/z}&=O(m\sqrt K J^{1/4}).
 \end{aligned}
$$
Only logarithms are suppressed in (1). There are polylogarithmically
many band pairs per encounter. All scans use $O(K+m)$ records
outside the auxiliary lists, with no scan of the long axis per
chunk. Summing over $O(H/m)$ chunks and adding the initial and
final layouts proves the grid bound. Error shares and adjoints
use the ideal-prefix hybrid, with no amplification around the
action calls.

At $J=H=Ks$ per tile in a fully dense $K$-by-$K$ run grid,
applying this bound independently to $(K/s)^2$ tiles still
budgets $K^3(K/s)^{3/4}$ even before the layout term. The
reduction in the repeated cost is insufficient for the full
transform.

The [checks](../../../tests/test_boxed_routing.py) compare the
padded skew actions, support on reverse paths and the two charge
inequalities. The [binary sweep tests](../../../tests/test_skew_uniform.py)
and [turn tests](../../../tests/test_grid_fuse.py) check the
amplitudes of the unchanged subroutines.
