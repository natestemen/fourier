# Unsigned subset readout by induction with one rectangle

15 December 2026. Forgetting the [Clifford blade phase](spin-padding.md#the-full-qft-can-forget-the-blade-phase)
allows a change of representation during readout. A binary
shuffle can be exposed coherently in a basis with one standard
Young index. Its other index may use an arbitrary multiplicity
encoding. The following reduction describes exactly which **outer
inductions** suffice for the unrestricted problem.

For a power of two $m$ put $L=\log_2 m$ and define
$$
  R_j=((m/2^j)^{2^j}),\quad 0\le j\le L,\qquad
  \Lambda=\sum_{j=0}^L R_j,\qquad
  \Gamma_{2i-1}=\Gamma_{2i}=2\Lambda_i\quad(1\le i\le m).
$$
The sum is rowwise. Thus $\Gamma$ replaces each cell of
$\Lambda$ by a two-by-two square.
At this scale the only large primitives required are one-sided
Young extractions on the public list
$$
 \boxed{\quad \operatorname{Ind}^{S_{|\Gamma|+m}}_
          {S_{|\Gamma|}\times S_m}
               ([\Gamma]\boxtimes[R_j]).\quad}                 \tag{1}
$$
The two inputs act on **disjoint** sets of letters. Every second
factor is a rectangle of exactly $m$ boxes, and the same first
factor works throughout. It has **only $L+1$ corners** and area
$4m(L+1)$. There is no
choice of LR basis, tableau sampler or prescribed inverse copy in
the assumption. This is different from [diagonal coupling of
two squares](../reductions/square-mask.md), where the two inputs are acted on
by the same permutation.

A quasilinear implementation of (1) with clean adjoints on the image
would yield a quasilinear full two-index Young QFT, hence also a
joint unsigned readout on the standard Fourier register. Conversely
a full QFT supplies (1) at quasilinear overhead. The reduction does
not yet give such a circuit for (1). Its new ingredient is an
explicit way of **splitting off a rectangle** despite completely
opaque output multiplicities. This lets a logarithmic list of
public shapes handle every possible pair of input diagrams.

## 1. What the binary subset sees

Write $I(A,B)$ for the outer induction in (1) with arbitrary
shapes $A,B$ of sizes $a,b$, and $n=a+b$. Its physical input is
$$
                 |X\rangle |p\rangle |q\rangle ,
      \qquad |X|=b,\quad p\in[A],\quad q\in[B].
$$
For $g\in S_n$ it moves $X$ to $gX$ and applies the induced
permutations between the increasing lists of $X^c,(gX)^c$ and
of $X,gX$ on $p,q$ respectively. Thus for an adjacent generator
one either swaps unequal bits or applies the appropriate Young
matrix at the occurrence rank of two equal bits. A one-sided
extractor $U_{A,B}$ intertwines this entire action with
$\bigoplus_\lambda \rho_\lambda\otimes I$ on a shape, a
standard tableau and arbitrary work. It can be an isometry into a
larger space. Its inverse is required only on its image.

Take the even positions $E$ as the second domain block and
the odd positions as the first. Split a permutation $g$ into
$X=gE$ and its two rank permutations in the output lists.
This is a reversible basis change by sorting. For $g=h^{-1}$,
$X$ is exactly the unsigned Clifford label $h^{-1}E$. Under
left translation the two rank permutations are themselves
left-translated by the rank changes in the previous paragraph.

Recursively apply a one-sided regular extractor to each of the
two rank permutations. The child shapes $A,B$ and their exposed
standard tableaux, together with $X$, now carry $I(A,B)$.
Apply $U_{A,B}$ once. The child shapes and all old copy records
may be retained as new copies. This constructs a one-sided
regular extractor at size $n$. In this encoding a single inverse
merge exposes the **whole** unsigned subset, even when the
children have nontrivial shapes. Copying the subset and restoring
the merge is a joint readout in this encoding.

There is a gauge issue if the input was already a standard
two-index Fourier state. The inverse merge alone cannot be
applied there. Instead, the [four-use decoder](../reductions/one-sided.md#3-four-uses-remove-all-opaque-multiplicities)
turns the recursive extractor into the standard two-index QFT.
Use its inverse, form the subset by a sorted join and transform
forward for a clean readout in the original basis. This charges
every conversion. For the full QFT itself the decoder is used
just once at the root. If the cost of a general merge through
size $n$ is $C(n)$, the recursive **one-sided** cost is
$$
 T(n)\le T(\lceil n/2\rceil)+T(\lfloor n/2\rfloor)
             +C(n)+\widetilde O(n).
$$
Inside this recursion there is no inverse or amplification of a child
call.

## 2. Two exact operations with opaque copies

**Padding.** If $A\subseteq A'$ and $B\subseteq B'$, append
to the binary word first $|A'|-a$ zeros and then $|B'|-b$
ones, and add deterministic row-order suffixes to both tableaux.
On the first $n$ letters all adjacent rules in §1 are unchanged.
Thus one call to $U_{A',B'}$ supplies $U_{A,B}$ by reporting the
first $n$ cells of its output tableau and their shape. The
suffix, large shape and all multiplicities are copies. This
also works coherently when $A,B$ are known from retained
registers, with the corresponding clean inverse.

**Splitting the maximal shape.** Let $C=A+B$ denote rowwise
addition with zero padding. Given $U_{A,B}$ we can embed an
arbitrary tableau of $[C]$ back into $I(A,B)$ with **one forward
and one inverse call**, using no postselection.

Use row-reading tableaux for both inputs. Split the positions of
the binary word into successive intervals of lengths $C_i$.
In each interval prepare the uniform superposition with $B_i$
ones. Denote this product with the two row tableaux by $v$.
It has norm one and is fixed by the consecutive row subgroup
$H=\prod_i S_{C_i}$. Adjacent exchanges of different bits permute
the summands, while equal bits act on two consecutive entries
of a single row in the relevant tableau. All signs are positive.

Here are the representation facts behind this preparation.
By the [Littlewood–Richardson rule](https://alco.centre-mersenne.org/item/10.5802/alco.369.pdf#page=4)
every shape of $I(A,B)$ is dominated by $C$. Indeed a lattice
semistandard filling of $\lambda/A$ of content $B$ has entries
at most $i$ in row $i$. The first $i$ rows therefore contain at
most $\sum_{t\le i}B_t$ new boxes. Equality for all $i$ forces
the unique filling by row numbers, which is legal for $C/A$.
Thus $C$ itself occurs exactly once. On the other hand an
$H$-invariant vector requires a shape dominating $C$ by horizontal
Pieri. Equality forces the unique row-reading line. Consequently
$$
                U_{A,B}v=|C,\mathrm{row}(C)\rangle |z\rangle
$$
for an unknown **unit** copy vector $z$. Exchange that fixed
tableau for the supplied arbitrary one and apply $U_{A,B}^\dagger$.
The result is the required equivariant split. All tableaux at this
copy are in the image by Schur's lemma. Even when $U_{A,B}$ was
implemented by padding, the full vector $z$, including any
superposition of suffixes, is prepared by this procedure.
No phase alignment between merges is necessary.

For a gate implementation of $v$, in each row prepare a uniform
permutation of the row positions by [reversible permutation encoding](../../../NEW_METHODS.md#146-an-actual-peripheral-improvement-near-linear-permutation-encoding).
Separate its binary subset and two rank permutations. Conditional
on that subset the rank permutations are independent uniform
states on fixed sizes $A_i,B_i$, so erase both by inverse
preparations. This is a clean uniform subset, including when
one size is zero. The total cost is quasilinear in $|C|$.

## 3. A logarithmic list of rectangles suffices

Take $m$ the smallest power of two at least the current node size.
Write $B_j=R_0+\cdots+R_j$, so $\Lambda=B_L$.
The row of index $i\le m$ has length
$$
          \Lambda_i=2m/2^{\lceil\log_2 i\rceil}-1,
     \qquad \lfloor m/i\rfloor\le\Lambda_i\le 2m/i .
$$
For $i>1$ use $2^{\lceil\log_2 i\rceil-1}<i$. The first
row also satisfies both bounds. Thus every possible child
shape fits in $\Lambda$, whose size is $(L+1)m$.
By §2 it is enough to handle $I(\Lambda,\Lambda)$.

Split the **second** $\Lambda$ carrier successively from the
last rectangle to the first, by the maximal-shape split on
$I(B_{j-1},R_j)$ for $j=L,\ldots,1$. Each split uses
(1) by padding $B_{j-1}$ to $\Gamma$, with $R_j$
unchanged. Substitute the binary words within the current
second-color positions in order. This gives a word with one
color for the original first $\Lambda$ and one for each $R_j$,
and one tableau per color. Substitution and its inverse are
stable ranked joins. They implement induction in stages, as
the rank change for each refined color is the composition of
its two successive rank changes.

Now merge the first $\Lambda$ carrier with $R_0$, then the
resulting carrier with $R_1$, and so on through $R_L$. At each
stage the binary word is the relative order of the accumulated
colors and the next rectangle, ignoring the later colors.
Retain the outer word obtained by collapsing the merged colors
to one symbol, and keep the merge copies. The two words
together recover the old word. Thus no copy of a consumed
subset needs to be erased. For every stage the first input
fits $\Gamma$, as shown below. Each merge costs **one** call
to (1). The final result intertwines the full induced action.
There are $2L$ calls for the splits including inverses and
$L+1$ calls for the merges. Input padding, refining the word,
rewriting the running shape and extracting the prefix at the
end all cost $\widetilde O(m)$ in total.

### Why the running carrier still fits

It is important that the rectangles were split off in the
opposite order to their addition. In the refined second input,
the first $j+1$ rectangle colors together have type exactly
$B_j$ on their own occurrence positions. This holds
by construction of the split, even for entangled inputs.
More explicitly, fix the outer word of the first carrier and
these $j+1$ rectangles against the remaining colors, along with
the remaining internal color order. Before the lower splits the
corresponding refined carrier was a single $[B_j]$.
All its subsequent splits intertwine the group on those positions.
After adjoining the first carrier, the merged type is therefore
supported in $I(\Lambda,B_j)$. Earlier merges merely
changed its representation basis. Treating the rectangles as
arbitrary independent shapes here would lose this support bound.

For any constituent $\tau$ of $I(A,B)$ one has
$$
                   \tau_{u+v-1}\le A_u+B_v .                   \tag{2}
$$
In an LR filling, the boxes of row $u+v-1$ strictly beyond
column $A_u$ have at least $v$ consecutive skew boxes in
their columns, so their entries are at least $v$. There can
be at most $B_v$ such boxes in a single row. To see this, read
the row from right to left and number every letter by its
occurrence count in the entire lattice word through this
position. The numbers strictly increase within the row because
the letters weakly decrease and every prefix is lattice. For
letters at least $v$ every number is at most $B_v$.

Apply (2) with $u=v=\lceil i/2\rceil$ and use monotonicity
of the parts. Since $B_j\subseteq\Lambda$, after any
of these merges
$$
             \tau_i\le 2\Lambda_{\lceil i/2\rceil}=\Gamma_i .
$$
This proves the claim for the public $\Gamma$ with no truncation.
A coherent fit check may bypass illegal inputs, which have zero
amplitude on the ideal trajectory. Charging errors on the ideal
trajectory also covers leakage of a physical implementation.

## 4. Accounting, converse and the remaining gate problem

Assume (1) costs $\widetilde O(m^\rho)$ through each public
size $m$, including precision, for $\rho\ge1$. The call count
in §3 and the recurrence in §1 give $\widetilde O(n^\rho)$
for the full QFT. A sufficiently small inverse-polynomial share
of the desired error per operation suffices by telescoping.
Every inverse is used on its ideal image. Prep work and
adjoints for the maximal-shape copies are included in that
count. The arbitrary extra records are kept inside the
one-sided extraction and consumed in the four-use decoder.
There is no need to scan them between merges.

Conversely a full QFT supplies $U_{A,B}$. Append a fixed
second tableau to each carrier and apply the two smaller
inverse QFTs. Interpret the resulting group elements as rank
permutations in the input shuffle and compose the full
permutation by sorting. The full forward QFT exposes the
standard first index with all other records as copies. That
construction gives the required adjoint by reversal.

This identifies an alternative to a joint Clifford circuit.
One needs an efficient transformation of an **unsigned binary
word with two attached Young tableaux**, one of which is always
rectangular. The second tableau is generally a quantum state,
even at a square rectangle. A scalar subset transform ignores
the equal-bit Young rotations of §1. The known [single signed
strip](../induction/batched-induction.md#2-a-signed-strip-of-arbitrary-size)
handles a one-row or one-column second factor, but its present
cost on a large first shape is not quasilinear. The reduction
leaves the cost of an unrestricted rectangular merge open. In
particular a tableau prefix can have many more corners than
the two endpoint shapes.

### The old pointwise width charge still reaches three halves

Even for $R_0=(m)$ the simple signed-strip implementation does
not immediately exploit the endpoint bound. At dyadic $m\ge4$
let $d=\lfloor\sqrt m\rfloor$ and $\sigma=(d,d-1,\ldots,1)$.
For each $0\le t<m$ consider the input whose first star immediately
follows the old prefix
$\sigma^{(t)}=(d+t,d-1,\ldots,1)$. It fits $\Gamma$ because
$\Lambda$ contains every diagram through size $m$ and the first
row of $\Gamma$ has length $4m-2$. Complete each old tableau
in row order. Before that star the prefix passes unchanged.
At the first star the [local rule](../induction/batched-induction.md#the-local-rule)
has **all $d$ removables and all $d+1$ addables** of the old
shape, with no filtering. The star is active with certainty.
These are $m$ different public stream positions on possible
inputs to one and the same transform.

Consequently accounting by the sum of the maximum interlacing
width at each public position still incurs at least $m(d+1)$.
This is a statement about a width budget. It supplies no gate
lower bound for a circuit batching positions, sharing shape
work or using a different factorization.

## 5. How few endpoint corners can a fixed pad have?

The construction works in any integer radix $b\ge2$. Round the
node size $n$ up to $m=b^L$ and take $R_j=(((b-1)m/b^j)^{b^j})$.
The new envelope has row lengths $bm/b^{\lceil\log_b i\rceil}-1$,
still at least $\lfloor m/i\rfloor$. Again dilate by two in
each direction. The first factor has $L+1$ corners and area
$4(b-1)m(L+1)$, the second factor has one corner and area
$(b-1)m$. The argument of §3 is unchanged. Taking
$b=\lceil\log_2(2n)\rceil$ for $n\ge2$ gives
$O(\log n/\log\log n)$ corners at quasilinear area.

This order is best possible for a **fixed universal prefix pad**
of quasilinear area. If a single diagram contains every shape
of $n$ boxes then its $i$th row has width at least
$\lfloor n/i\rfloor\ge n/(2i)$ for $1\le i\le n$, by taking
$i$ such rows and adding the remainder to row one. Conversely
these floor lengths suffice. Let the first $n$ rows consist of
$t$ constant-width intervals with endpoints
$0=i_0<i_1<\cdots<i_t=n$. Evaluating the lower bound at the
beginning of each interval gives
$$
   \mathrm{area}\ \ge\
   \frac n2\sum_{j=1}^t
          \left(\frac{i_j+1}{i_{j-1}+1}-1\right)
        \ge \frac{nt}{2}\left((n+1)^{1/t}-1\right).
$$
The last step uses the arithmetic and geometric mean inequality.
Area $n\operatorname{polylog}(n)$ forces
$t=\Omega(\log n/\log\log n)$. At area $O(n\log n)$ the
stronger bound $t=\Omega(\log n)$ follows since
$(e^x-1)/x$ is unbounded for $x=\log(n+1)/t$ tending to infinity.
The dyadic construction achieves this second order as well.
This does not preclude a reduction using several different
pads or another way to encode the incoming carriers.

The [dense reference](../../../experiments/blade_group.py) and
[checks](../../../tests/test_blade_group.py) test both color pads, the
maximal split in opaque complex gauges, a two-rectangle split
and reassociation including multiplicity two, and the standard
two-index decoder and unsigned readout through size five. The
finite instances use small diagrams rather than the asymptotic
envelopes for matrix evaluation. The envelope inequalities are
checked separately.
