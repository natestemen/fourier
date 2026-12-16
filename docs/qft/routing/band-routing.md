# Routing with bands of complete rows

This is an improvement to the [panel routing argument](../induction/routing.md).
It uses the mixed exchange and local signed-run storage of §§1–2 there
and the reversible permutation network of §§4–5. It replaces the
panel algorithm in §3 and the coupled recurrence in §6. The new
panel exchange uses **only opposite signs**.

Fix an integer $\ell\ge6$ independent of the input size and put
$$
       q=1+\frac1\ell,\qquad p=q+\frac12 .
$$
The bounds below, conditional on the mixed exchange primitive and the
[full-transform reduction](band-grid.md), are
$$
 P_n(b)=\widetilde O_\ell\bigl(\sqrt n\, b^q\bigr),
 \qquad F(n)=\widetilde O_\ell(n^p).
$$
Here $P_n(b)$ is the controlled action of an arbitrary permutation of
$b$ consecutive labels in a standard tableau of size at most $n$.
In particular $\ell=6$ gives $p=5/3$. The constants need not be
uniform in $\ell$. One can choose a larger fixed $\ell$ for a
smaller fixed exponent. Taking $\ell$ to grow with $n$ would need
separate estimates.

## 1. Interfaces and reseeding

The full transform $F(n)$ is a **coherent direct sum**. It preserves
a size register $0\le d\le n$ and implements the QFT of $S_d$,
with the input permutation extended by fixed points to the public
capacity $n$. The two output words are ordinary tableaux of size
$d$ with inactive padding. Store actual box coordinates, so that a
Young generator or the signed-run conversion can work on a subword
without scanning its preceding shape. The size-zero transform is
the identity. No direct sum is implemented by looping over its
possible sizes.

Here are two useful conventions for calling a fixed-size action.

* On a straight tableau of active size $d$ and capacity $n$, append
  boxes to row one to obtain $n$ boxes, using the initial empty row
  when $d=0$. Extend any desired permutation by fixed points. In a
  decomposition into public chunks, act on each public chunk,
  including its inactive suffix, with the unwanted positions fixed.
  The overall group element preserves the added boxes and the active
  outer shape, so the extra records erase at the end. This applies
  to either full-transform output word. In particular a QFT on a
  variable subgroup can call fixed-width actions on its own output.
* Inside an arbitrary skew word of public length $b\ge w$, an active
  interval of length $d\le w$ can start at a coherent offset $a$,
  $0\le a\le b-d$. Extract the $w$ consecutive records starting at
  $\min(a,b-w)$, with the supported permutation extended by fixed
  points on the other records. Use one $P_n(w)$ and reverse the
  record routing. The routing here is an encoding change, realized
  by sorted joins or a reversible controlled shift of the records.
  It is undone on the same slots and is separate from the group
  action. If there are only $d$ records in a supplied skew word, one
  may instead append boxes to row one of its known outer endpoint
  until it has $w$ records. This uses an ambient cap enlarged by at
  most $w$. The spectators erase against the preserved endpoint.
  Whenever the surrounding word has enough records the first
  implementation avoids any change of ambient cap.

For the second convention the offset and length must be supplied
by unchanged controls. A coherent array of group elements supported
on the required positions can be assembled by sorting and prefix
counts. The nonrecursive work for a word of length $b$ is
$\widetilde O(b)$, plus any cost of converting its representation.
The restriction to an interval depends only on differences of the
box contents, and no adjacent generator outside that interval is
required by the definition of the supported group element.

For a representation $D$ of $S_d$, $d\le w$, use the isometry
$$
 E_D|\psi\rangle=(F_d\otimes I)
       \frac1{\sqrt{d!}}\sum_{g\in S_d}|g\rangle D(g)|\psi\rangle .
$$
The variable uniform permutation uses factorial digits on the
first $d$ slots and identity digits thereafter. The
[near-linear permutation conversion](../../../NEW_METHODS.md#146-an-actual-peripheral-improvement-near-linear-permutation-encoding)
works at the public capacity. $F_d$ is one call to $F(w)$ with the
size register $d$. Given any isometric copy $J_t$ of $\lambda$,
the real Fourier convention and Schur orthogonality give
$$
 E_D J_t|j\rangle=\frac1{\sqrt{d_\lambda}}
          \sum_i|\lambda,i,j\rangle J_t|i\rangle .           \tag{1}
$$
Thus a change from a known seed $s$ to another seed $s'$ in the
same irrep costs one extraction and its inverse. Exchange the two
specified standard indices on the last Fourier register, controlled
by the shape, and leave all other indices unchanged. If the seeds
coincide do nothing. This maps $J_t|s\rangle$ to $J_t|s'\rangle$
for every multiplicity, with no choice of a multiplicity basis.
For an initially arbitrary carrier index, save that index and a
copy of the shape before substituting a prescribed seed. Reverse
the saving operation only when restoring the original carrier.

An intertwiner $W$ from $D$ to $D'$ carries $J_t$ to the copy
$WJ_t$ when $W$ is an isometry. Equation (1) therefore commutes
through such a change of representation, with the group action
updated to $D'$. This is the interface used for a moving band.
Its length and assigned shape are fixed by unchanged external
registers. The carriers on disjoint bands can be treated
simultaneously, since their groups commute. In the panel application
the intertwiner is the stable permutation of whole bands. In the
[grid application](band-grid.md) the action on a frontier must
represent the **whole** band, including positions still outside the
processed region.

## 2. The row bands

Take a chunk of public capacity $w\ge1$ and active size at most $w$.
Replace its carrier by the row-reading standard tableau of its
shape $\nu$, using (1). For $j=0,\ldots,\ell-1$ take as band $j$ all
complete rows in the following public ranges of one-based row indices:
$$
 \begin{cases}
 1\le i\le\lfloor w^{1/\ell}\rfloor,&j=0,\\
 \lfloor w^{j/\ell}\rfloor<i\le\lfloor w^{(j+1)/\ell}\rfloor,
       &1\le j<\ell .
 \end{cases}
$$
The band is a translated straight partition $\lambda_j$,
possibly empty. Its labels form a consecutive interval. Its height
and width have public bounds
$$
       H_j=\lfloor w^{(j+1)/\ell}\rfloor,\qquad
       V_j=\lfloor w^{1-j/\ell}\rfloor .                  \tag{2}
$$
Indeed $\nu_i\le w/i$, and the first range includes row one.
Empty bands are retained as identity slots. The complete row
condition is important. The boxes within one band can be filled
by **any** standard tableau of $\lambda_j$ with all other labels
fixed. The rows above it have smaller labels and those below it
have larger labels. The contents for the band differ from those
of $\lambda_j$ by a common shift. Hence the span of these fillings
is exactly a copy of $\rho_{\lambda_j}$ in the restricted Young
representation, with the same matrix convention. This proves the
hypothesis of (1) independently for each band. The statement remains
true for the transported copies after any stable band permutation.

A row-reading seed of $\lambda_j$ gives at most $H_j$ horizontal
runs. A column-reading seed gives at most $V_j$ vertical runs. Call
these orientations H and V. In either orientation give run number
$i$ capacity $\lfloor w/i\rfloor$, using separate public layouts for
the two orientations. The total length capacity for either layout
is $O(w\log(w+1))$. Orientation choices below depend only on the
public indices and the public stage. Shapes, lengths and seed words
are computed against the saved chunk shape, with no measurements.
For example, enumerate its cells with segmented ranks, restrict to
the fixed row ranges and sort within each range by row or column.
A column-reading seed can differ by a phase from a signed-chain
basis vector. Compression and its inverse keep that phase, and
the reseeding in (1) acts on the actual standard indices.

The central count is
$$
      H_j V_k \ \le\ w^{1+(j+1-k)/\ell}
                        \ \le\ w^q\qquad(j\le k).          \tag{3}
$$
For two bands give the smaller index orientation H and the larger
index V, breaking ties by their public identities. Their stable
block exchange is a fixed list of at most $w^q$ mixed run exchanges.
Each costs $\widetilde O(\sqrt n)$ by the
[local ribbon implementation](../induction/routing.md). Padding and masks
cover the unknown lengths. No ordinary skew action or smaller
Fourier transform is called at an individual run crossing.

## 3. A panel schedule with linearly many reseedings

For a fixed stable exchange of two panels of total length $b$, take
a sufficiently large fixed integer $M$ and $w=\lfloor b/M\rfloor$.
For $b<2M$ use direct adjacent generators. Otherwise split each
panel into chunks of size $w$ with a final shorter chunk as needed.
There are at most $2M+2$ chunks altogether. Save the original chunk
indices and seed every chunk as in §2. The initial public order
inside each panel is chunk first, then increasing band index.

Use the following schedule. A **group** consists of all bands with
one given index from one panel, in original chunk order.

1. Within either panel, stably collect all bands of index zero,
   then index one, and so on. At stage $j$, the lower groups have
   already been collected. Orient all bands of index $j$ as H
   and all remaining higher bands as V. Stably partition the
   remaining band slots by moving the bands of index $j$ left
   over the higher indices. Every crossing satisfies (3). The
   schedule depends on the slot identities, including empty bands.
2. Exchange the two resulting lists of $\ell$ groups stably.
   There are $\ell^2$ consecutive group exchanges. Before each,
   orient the participating groups according to (3). At equal
   indices choose the first panel's group H. Exchange the two lists
   of bands by a stable adjacent schedule. All pairs in this
   group exchange now have the prescribed orientations.
3. Undo the two within-panel collection schedules at their new
   locations. Use the same orientations for each reversed stage
   and the adjoints of its mixed exchanges. Restore row-reading
   orientation for every band. The chunks have reassembled, so
   restore the saved carrier indices by (1) on their new public
   intervals and clear the saved shapes.

At a change of orientation expand to ordinary box words, perform
the reseedings on the indicated bands, then recompress. Each band
now has a known consecutive interval conditional on the saved
shapes and the public order. Use the second interface of §1 even
if the band has moved away from its original chunk. A band can
be reseeded in the transported copy of its irrep. To see that the
entire procedure gives the intended permutation, commute each
change of seed through each later stable exchange by (1).
They cancel on the row-reading carriers after restoration. The
stable sorts, group exchange and stable unsorts together preserve
all internal orders and exchange the original panels. This also
shows that no uncomputed phase or old boundary is being used as
a record of the intermediate permutation.

There are $O_\ell(1)$ orientation stages and $O_\ell(M)$ bands.
Thus the number of extractions, including initial chunk saving
and final restoration, is $O_\ell(M)$, **with constant independent
of $M$**. In contrast, up to $O_\ell(M^2)$ band pairs are exchanged.
There is no extraction between pair crossings within an oriented
stage. The number of physical mixed run exchanges is at most
$O_\ell(M^2 w^q)$ by (3). The nonrecursive conversions cost
$\widetilde O_{\ell,M}(b\sqrt n)$ by the harmonic capacity bound
and the local preparation result of [§2 of the routing note](../induction/routing.md).
Even routing the whole length-$b$ word separately for each band
fits this additive budget. The panel recurrence is therefore
$$
 B_n(b)\le C_\ell M\bigl(P_n(w)+F(w)\bigr)
           +\widetilde O_{\ell,M}(\sqrt n\, b^q).            \tag{4}
$$
Here $B_n(b)$ denotes the cost of the fixed panel exchange. Child
terms denote envelopes over shorter public widths, or equivalently
one can use the actual widths of the children separately.

## 4. Controlled action and the full-transform recurrence

By [§§4–5 of the routing note](../induction/routing.md), write $U_n(b)$ for
the stable gather of even positions before odd positions. The fixed
Beneš controls are computed by alternating-cycle coloring with
pointer doubling. For odd $b$ a dummy edge is used only when
computing those controls. The two routing recurrences, valid above
bounded bases, are
$$
\begin{aligned}
 P_n(b)&\le P_n(\lceil b/2\rceil)+P_n(\lfloor b/2\rfloor)
                        +2U_n(b)+\widetilde O(b),\\
 U_n(b)&\le U_n(a)+U_n(b-a)+B_n(\lceil b/2\rceil)
                        +\widetilde O(b),
       \qquad a=2\lfloor b/4\rfloor .                      \tag{5}
\end{aligned}
$$
All child permutations are computed as data, used once, and erased
from the preserved parent permutation. The recursive circuits do
not acquire an extra control or a synthesis factor at each level.
Direct reversible adjacent sorting gives a separate
$\widetilde O(b^2)$ option for $P_n(b)$.

For clarity, the input needed from the
[band grid](band-grid.md) is the following inequality for
$w=\lfloor n/M\rfloor$ and an absolute ambient enlargement factor
$c\ge1$:
$$
 F(n)\le C_\ell P_{cn}(n)
       +C_\ell M\bigl(P_{cn}(w)+F(w)\bigr)
       +\widetilde O_{\ell,M}(n^p).                        \tag{6}
$$
One may take $c=2$ for padding an isolated skew subword by at most
$n$ boxes. The first term permits a bounded number, depending only
on $\ell$, of whole-word actions. For example the final stable
unsort of all bands on either output axis is a single permutation
computed from saved sizes and applied to that entire word. It
costs one $P_n(n)$ per axis. The individual carrier restorations
after unsorting use only their public chunks. Smaller calls for
frontier actions may be on isolated subwords with the padding
described in §1. The constants multiplying calls in (4) and (6)
can be enlarged to one $C_\ell\ge1$ independent of $M$ and the
accuracy. The additive constants may grow with $M$.

The variable-size convention for (6) is essential. At cap $n$
the slots of a chunk are fixed public intervals, with actual
length the size of their intersection with the active prefix.
An inactive chunk or band contributes no boxes, and group actions
on inactive positions are identities. The recursion calls the
direct-sum transform of cap $w$ for all the varying lengths.
All masks and lengths come from retained sizes or irrep shapes.
For a bounded cap the direct sum can be compiled as a single
finite-dimensional unitary, with a polynomial in the logarithm
of inverse error for synthesis. The same induction thus covers
the shorter last chunk and coherent superpositions of band sizes.
No factor for enumerating possible subgroup sizes occurs.

## 5. Simultaneous induction

Fix a top size $N$ and one precision parameter $L\ge\log_2(2N)$.
Bound all nonrecursive terms by the indicated powers times
$K_{\ell,M} L^D$ for a fixed $D$. We allow ambient caps up to $cN$
and induct on the **interval length** $b\le N$. At step $b$, first prove
the panel, gather and controlled-action bounds for every ambient
$n\ge b$ up to $cN$, in that order. Then prove the full transform
bound at size $b$. This order accommodates the calls $P_{cn}(n)$
and the padding of shorter skew words in (6). In (4) use the
consecutive window inside the existing panel word. The controlled
action recursion keeps its ambient cap. Only the full grid needs
to enlarge it for an isolated skew word.

Put
$$
 \gamma=1-2^{1-q}>0,\qquad \beta=\gamma/8,\qquad
 \delta=\frac1{8 C_\ell \sqrt c}.
$$
For a sufficiently large $A$ the claimed bounds are
$$
\begin{aligned}
 B_n(b)&\le \beta^2\delta A\sqrt n\, b^q L^D,\\
 U_n(b)&\le \beta\delta A\sqrt n\, b^q L^D,\\
 P_n(b)&\le \delta A\sqrt n\, b^q L^D,\\
 F(b)&\le A b^p L^D .
\end{aligned}
$$
To verify (4), measure costs in units of $A\sqrt n\,b^q L^D$.
Its recursive part is at most
$$
 C_\ell\left(\delta M^{1-q}+
                    M^{1-p}\sqrt{b/n}\right).
$$
For (6) measure costs in units of $A n^p L^D$. Its recursive
part is at most
$$
 C_\ell\sqrt c\,\delta+
      C_\ell\bigl(\sqrt c\,\delta M^{1-q}+M^{1-p}\bigr).
$$
The first term here is $1/8$. Since $q>1$ and $p>1$, one can fix
$M$ so large that the upper bound for (4) is at most
$\beta^2\delta/2$ and the parenthesized contribution including
$C_\ell$ in (6) is at most $1/8$. The whole-word calls in (6)
therefore leave room for all other costs.

In either split in (5) the sum of the children's $q$ powers,
divided by $b^q$, tends to $2^{1-q}=1-\gamma$. Beyond a fixed
threshold it is at most $1-\gamma/2$. In units of their respective
claimed bounds, the gather recurrence adds at most $\beta$ for
the exchange and the controlled-action recurrence adds $2\beta$
for the two gathers. Both are strictly contractive. Enlarge $A$
after fixing $\ell$ and $M$ to absorb the additive terms and the
bounded bases. Alternatively one may apply the direct quadratic
option wherever it is cheaper. All these comparisons use increasing
bounds, so taking envelopes over smaller public sizes is harmless.

For final isometry error $0<\epsilon\le1$ take
$$
 \tau=\left(\frac{\epsilon}{C_0(cN+2)}\right)^{10},
 \qquad L=\lceil\log_2(2cN/\tau)\rceil .
$$
Use tolerance $\tau$ at the local arithmetic, preparation and
synthesis primitives, including their full workspace error on the
promised ideal inputs with arbitrary reference systems. Count each
such invocation at least once in the nonrecursive work. Under those
local estimates the induction bounds their number by
$O_{\ell,M}(N^p L^D)$. Telescoping with ideal prefixes and physical
unitary suffixes gives total error at most
$O_{\ell,M}(N^p L^D)\tau\le\epsilon$ for a sufficiently large fixed
$C_0$. The same comparison applies to inverse circuits on the ideal
images. No amplification surrounds the recursive extractions.
Consequently the exponent $p=3/2+1/\ell$ has only a fixed
polylogarithmic overhead for each fixed $\ell$.

For $\ell=6$ the [recurrence audit, §4](five-thirds-audit.md)
counts the extractions and proves strict inequalities with rational
bounds. A sufficient example is $C=464$, $c=2$, $M=2^{144}$.
This is an existence argument and makes no practical crossover claim.
