# A normalized two-color unitary and its physical output

There is a directly implementable family of the
[paired LR map (5a)](color-kernel.md#removing-the-remaining-indices-inside-each-color).
It includes the two-square balanced case and allows unequal rectangle
heights. The scalar transform is the existing [exterior Hahn
circuit](../recoupling/crossed-hahn.md). The additional steps here
identify its phase in the colored kernel, remove two interval
reversals, and turn the compact output into the **actual two signed
hit tables** using a pair of physical Bell states.

Use positive integers $w,b,p,q$ with $q=p+e$, $e\ge0$. Let
$$
 \theta=(w^p),\qquad \alpha=\beta=(b^q),\qquad
 m=bq,\qquad h=\min(w,b).
$$
The two copies of $[\alpha]$ at a given peak are identical.
The input multiplicity is one at every allowed peak. Write
$K\ge\max(p+q,w+b)$ and let $\delta$ be the common physical
Bell and reset saving. The proposed costs, with polylogarithms
suppressed, are

* $\widetilde O(m)$ from compact peak labels to the paired LR
  outputs (5a), or to the two full straight tableau words of (5),
* $\widetilde O((b+q)^{3-\delta})$ from compact peak labels to the
  physical two-color tables on the V column-reading and H
  row-reading lines, using the [Bell](physical-bell.md) and
  [reset](collective-reset.md) hypotheses.

The second circuit avoids a whole $S_m$ Fourier inversion. Both
claims use the compact incoming multiplicity label. Section 2
accounts separately for consuming the explicit input copy $|I\rangle$.
These bounds give a genuine speedup for the stated local map.
For many colors the remaining two carriers and the new anchor
can fail to be rectangles, so the proof does not iterate in general.

## 1. The whole normalized matrix

Let $\delta'$ range over diagrams in $(h^p)$, padded by zeros,
and put
$$
 T=(w+b-\delta'_p,\ldots,w+b-\delta'_1,
                b^e,\delta'_1,\ldots,\delta'_p).
$$
These are all peaks, by the [rectangular LR calculation](../recoupling/crossed-hahn.md#1-statement).
Write $J$ for the unique real copy of $[\alpha]$ up to sign.
Set $I=J$ on the input copy basis. When H is the shortest reference,
use its specified positive row line to fix $J$. In particular this
applies for $e=0$ and constant $\delta'_i=d$, including
$w=p=q=t$, $b=2t$, $d=t$. It also applies when $e>0$ and
$\delta'_i=h$.

Use $\bar\xi^{w,p}$ to denote complement with a half turn in a
rectangle. For $\xi\subseteq(h^p)$ put
$$
 s=|\xi|,\qquad \kappa=\bar\xi^{w,p},\qquad
 \nu=\bar\xi^{b,q},\qquad z=(m-s,s).
$$
The ordered color word in (5) is $1^s0^{m-s}$. The two factors
in its stabilizer have labels $\xi,\nu$ on either side. Both
subductions have multiplicity one by rectangular duality. Use
the same real isometry $U$ on the two sides. The output for
this label in (5) is the vectorization of
$$
          P_\xi/\sqrt{d_\xi d_\nu},\qquad P_\xi=UU^T .
$$
Here $P_\xi$ projects to straight tableaux of $\alpha$ having
shape $\xi$ after $s$ steps. The scalar multiplying this unit vector
is exactly
$$
 f_{T,\xi}=\det H[Y(T),X(\kappa)],\qquad
 \begin{cases}
 Y(T)=\{\delta'_i+p-i:1\le i\le p\},\\
 X(\kappa)=\{\kappa_i+p-i-\max(w-b,0):1\le i\le p\}.
 \end{cases}                                                     \tag{1}
$$
Use increasing subsets for both minors. Here $H$ is the one-particle
matrix with effective widths $(w,w+e,b,b+e)$ and height $p$ in
[the Hahn circuit](../recoupling/hahn-circuit.md#1-converting-the-hypergeometric-weight-into-an-integer-hahn-transform).

To see the normalization directly, use [the kernel block swap
(6)](color-kernel.md#4-a-formula-for-the-matrices-using-just-block-swaps).
The child anchor is empty. The child contributes
$\sqrt{d_\xi/s!}$ times the identity on its two indices, by the
Fourier transform of the identity matching. Reversing both chain
labels preserves their Kronecker delta. The two old restrictions
$[\theta]\downarrow S_{wp-s}\times S_s$ force the same $\xi$
and $\kappa$ as above. For fixed normalized tableau indices
in $[\xi]\otimes[\nu]$, the swap of the two $s$-intervals
interchanges the $[\xi]$ indices. Thus in summing the child delta
only the matching index contributes, by the scalar intertwiner
in [the crossed formula](../recoupling/square-recoupling.md#2-proof-in-the-unrestricted-open-rectangle).
In particular there is no extra factor $d_\xi$. Denote this scalar
overlap by $W$ and put $D_\lambda=d_\lambda/|\lambda|!$.
The unscaled kernel on this block is
$W\sqrt{D_T D_\kappa D_\xi}/D_\theta$. Multiplying by the
normalization in (5) and the Frobenius norm of $P_\xi$ gives
$$
           W\frac{\sqrt{D_T D_\kappa D_\xi^2 D_\nu}}
                    {D_\theta D_\alpha}.
$$
These are exactly the four-corner dimensions in the crossed
formula. Every real line convention occurs twice with identical
ordering, once for each of the opposite margins. Hence their
signs cancel. The exterior Hahn identity proves (1), including
its signs, and gives an orthogonal matrix on **all** compact peaks.

## 2. The copy registers and the costs

Apply the transpose exterior Hahn transform to $Y(T)$. The
elementary cascade costs $\widetilde O(ph+1)$, at most
$\widetilde O(m)$, by the [aspect-ratio bound](../recoupling/hahn-circuit.md#5-exterior-powers-and-aspect-ratios).
The peak can be consumed on the compact unitary or retained as a
control for (5). Recover $\xi$ and $\nu$ by the complement rule.
Compute the histogram reversibly.

For (5), prepare independent [uniform tableaux](../growth/sparse-tableau.md)
of $\xi,\nu$. Append the rotated second tableau to the first,
reversing the order of its labels. This bijects the product onto
the tableaux selected by $P_\xi$. Copy the resulting word to
the other register. The norm is $1/\sqrt{d_\xi d_\nu}$ as
required. Clear the auxiliary shapes from the first $s$ entries
and the known rectangle.

For paired LR registers in (5a) one can choose the product-group
coordinates on the first interval in forward order and on the
second in **reverse** order, on both axes. This is the same
subgroup with a different identification of the second factor.
The concatenation just described is then an intertwiner $U$ since
a half turn and a reversal of label order preserve successive
content differences. Copy the two original tableaux into a register
before concatenation to get the specified copy encoding for $U$.
Do this independently for both factors $U,V$. With forward order
required on both intervals, the second tableau index must be acted
on by the long reversal. Its charge can be included in the outer
carrier-adapter budget. In (5) the two changes cancel exactly
in $UU^T$ regardless of order.

On the prescribed shortest H line, the actual input $|I\rangle$
can be erased by attaching row reading, applying inverse carrier
extraction, and reversing [the unique signed reference expansion](color-kernel.md#2-why-the-prescribed-h-reference-always-works).
This works since $I=J$ is the only copy and all parameters are
retained. It costs $\widetilde O(m^{3/2}+K^{1/3}m^{4/3}+K^2)$
under the existing boxed bounds. Thus the previous two compact
costs do **not** give a subcubic in $t$ gate count from a supplied
full tableau copy for the two-square example. The input adapter
already appears in the budget of the global reduction.

## 3. The physical output without a symmetric-group Fourier inversion

Use $E=\mathbb C^b\otimes\mathbb C^q$ in row-major order and two
copies of its exterior algebra, color one before color zero. For
$|\xi|=s$, let $F_\xi\subseteq\bigwedge^s E$ be the sector
of row and column types $\xi^\top,\xi$. Set
$$
      B_\xi=\frac1{\sqrt{\dim F_\xi}}
                     \sum_l |l\rangle_1\otimes *|l\rangle_0,       \tag{2}
$$
with a real orthonormal basis of $F_\xi$ and the real Hodge map
in this row-major order. Thus $*|D\rangle$ is the complementary
mask with the sign of sorting $D,D^c$. If $n_{c,i}$ is the
number of occupied sites in color $c$, row $i$, include the
additional phase
$$
                   (-1)^{\sum_{i<j} n_{0,i} n_{1,j}}.             \tag{3}
$$
Equation (3) changes from color-major to row-major order, keeping
color one before color zero within a row. Name both axes by the
original slots. The signed descent on the two prescribed indices
is precisely $\sum_\xi f_{T,\xi} B_\xi$ with (3) applied.
The color-zero and color-one masks need not be complementary in
an actual basis term of (2), because the sector projector is not
diagonal in masks.

**Identify the line.** The signed exterior realization is the
[exterior model of the color multiplicity](color-rank.md#1-exact-multiplicity-space)
with $b,q$ modes instead of $2t,t$. In the chosen carrier indices
the row and column groups have determinant weights $q$ and $b$.
Exterior duality decomposes the first color as the sum of
$F_\xi$ with no repeated pair of types. Hodge duality pairs
$F_\xi$ with $F_\nu$ on the second color, giving (2) as the
unique normalized determinant line up to a sign. In the singleton
description the same label $\xi$ is the restriction to the first
$s$ equal-color slots, by Schur–Weyl duality and the sign twist
on V. This identifies the image of the block $P_\xi$.

**Fix every sign at once.** Compare to a separate test state in
the full two-color space, allowing all $\xi\subseteq (b^q)$.
Take the ordinary one-color closed inverse on the straight
column and row readings, with each edge independently in the
positive equal superposition of the two colors. Its coefficient
on $P_\xi/\sqrt{d_\xi d_\nu}$ in the normalized representative
description is
$$
             2^{-m/2}\sqrt{\binom ms\frac{d_\xi d_\nu}{d_\alpha}}.
                                                                    \tag{4}
$$
Indeed every identity section on the straight carrier is the
same positive multiple of the identity. On the physical side the
one-color table is full with coefficient $+1$ for the **ordinary
column-reading tableau**. In signed-path coordinates the Ferrers
phase is $(-1)^{b\binom q2}$, canceled by the same sign from
expanding the full columns in increasing-content gauge.
With independent equal colors the physical state is therefore
the wedge of $(e_{j,1}+e_{j,0})/\sqrt2$ over all sites $j$ in
increasing order. This also follows directly from [signed orbit
compression](color-kernel.md#signed-orbit-convention), where only
complementary pairs of masks are populated, and sorting the two
lists within each V run gives the split wedge sign.

In color-major order that wedge is
$2^{-m/2}\sum_D |D\rangle_1 *|D\rangle_0$. Changing its basis
to the real sectors gives the positive coefficients
$2^{-m/2}\sqrt{\dim F_\xi}$ on (2). They equal (4), also by
the hook formula. Since all are nonzero, this fixes the sign
on every label. The comparison state need not lie in the descent
image. It calibrates the common reconstruction map on the full
pair of carrier lines.

**Prepare (2).** Prepare a physical Bell state for each of the
row and column factors, with the spectator index highest.
On each side combine the two indices into one array by the
[inverse split](joint-seed.md#2-splitting-the-child-and-bending-both-legs).
The unused array is the signed Ferrers state. Clear it including
its phase. These transfers use identical real matrix units on
the two sides, so they produce the full real Bell state of
$F_\xi$ regardless of basis convention. Apply Hodge on the
second array and erase $\xi$ coherently against the column type
of the first, using a reset read and its inverse. Apply (3)
and route the arrays into the required color order. The operations
use a constant number of Bell preparations and transfers on
side at most $b+q$, plus $\widetilde O(m)$ layout and the
compact transform. Ideal image errors telescope for the full
superposition, including the adjoint.

## 4. A closed form for the two-square endpoint

Take $p=q$, $w=t$, $b=2t$, and $\delta'_i=t$ throughout.
Write $u_\xi=\dim S_\xi(\mathbb C^p)$ and use content
$c(i,j)=j-i$. The exact amplitude ratio is
$$
 \frac{f_{T,\xi}}{f_{T,\varnothing}}
       =(-1)^{|\xi|} u_\xi
           \sqrt{\prod_{x\in\xi}\frac{t-c(x)}{2t-c(x)}}.        \tag{5}
$$
The empty coefficient is positive from the zero-survivor
term of the kernel. Indeed (1) uses the **last** $p$ rows of
$H$. In [the degree-reversed Hahn identity](../recoupling/hahn-circuit.md#1-converting-the-hypergeometric-weight-into-an-integer-hahn-transform)
they become the first $p$ orthogonal polynomial degrees, with
the alternating column sign. Put $l_i=\xi_i+p-i$ and $N=p+t-1$.
The column sites are $N-l_i$, so the squared weight is proportional
to
$$
            \prod_{i<j}(l_i-l_j)^2
                 \prod_i \binom{N+t-l_i}{t}.
$$
Dividing by the empty-diagram expression gives (5) by Weyl's
formula and the successive ratios of the binomials. The
alternating signs give $(-1)^{|\xi|}$.

The mean surviving size is $p^2t/(2p+t)$. To verify this,
the one-variable weights on $0,\ldots,N$ make the operator
$$
 L f(x)=(x+1)(N-x)(f(x+1)-f(x))
         +x(N+t+1-x)(f(x-1)-f(x))
$$
self-adjoint by detailed balance. It preserves degrees and has
leading eigenvalue $-j(j+t+1)$ on degree $j$. Thus its monic
eigenpolynomials are the monic orthogonal polynomials.
In the squared determinant ensemble the expectation of
$\prod_i(z-l_i)$ is the degree-$p$ monic polynomial. This follows
by multiplying one Vandermonde by that product to append $z$
and expanding against the other determinant in orthogonal
polynomials. The coefficient of $x^{p-1}$ in $Lx^p$ is
$pN+\binom p2(2N+t)$. Dividing by the difference of the two
leading eigenvalues gives
$\mathbb E\sum_i l_i=(pN+\binom p2(2N+t))/(2p+t)$.
Subtract $\binom p2$ to obtain the mean. In particular, for
$p=t$ the first color carries $5t^2/3$ hits in expectation.

## 5. The incoming column line is a nonintersecting walk

For $q=p$ and $\delta'=(d^p)$, the actual signed V input also
has a formula with no LR matrix elements. Write
$\lambda_j$ for the shape after $j$ full columns of height $p$.
It must have the form
$$
 \lambda_j=(w+j-\delta^{(j)}_p,\ldots,w+j-\delta^{(j)}_1,
                   \delta^{(j)}_1,\ldots,\delta^{(j)}_p).
$$
Indeed the first $j$ columns have straight carrier $(j^p)$, so
the same rectangular LR rule applies at every cut. Each part of
$\delta^{(j)}$ increases by zero or one, starting at zero and
ending at $d$. Conversely these conditions and the partition
inequalities suffice. Define strictly decreasing sites
$$
        n_i(j)=\min(w,j)-\delta^{(j)}_{p+1-i}+p-i .
$$
Before $j=w$ each site stays put or increases by one, afterwards
it stays put or decreases by one. For an edge $j\to j+1$, put
$D=\min(|w-j|,|w-j-1|)$ and let $l$ be the larger of its two
site values. Give this single-particle edge weight
$$
 B_j=\begin{cases}
 (l+D+1)/\sqrt{(2l+D+1)(2l+D+2)} &\text{stay},\\
 l/\sqrt{(2l+D)(2l+D+1)} &\text{move}.
 \end{cases}
$$
Let $P(v)$ be the product over all edges of all particles on a
legal path $v$. The coefficient of $J|\mathrm{column}\rangle$
in the signed V basis is
$$
      (-1)^{b\binom p2}\sqrt{P(v)/\sum_{v'}P(v')}.             \tag{6}
$$
The square root is outside the product of the displayed weights.
The denominator also equals the minor, between the two endpoint
sets, of the product of the one-particle transition matrices,
by Cauchy–Binet. Their minors are nonnegative since on a
bidiagonal layer the only collision-free assignment preserves
order.

### Magnitudes

In $\mathbb C^{2p}$ take the first coordinate $p$-wedge repeated
$w$ times and then the last coordinate $p$-wedge repeated $b$
times. These are highest determinant vectors on the two blocks,
with the two rectangular Specht indices in column reading.
By the [direct-sum placement formula](../recoupling/crossed-hahn.md#2-a-polynomial-identity-for-the-crossed-normalization),
conditional on the total shape $T$ their Specht projection has
the given old index and new index $J|\mathrm{column}\rangle$,
up to a scalar. The shape is present since it admits the two
determinant characters. Reading the intervening shapes thus
gives exactly the squared signed amplitudes. Each interval
between two readings has only its vertical Pieri line.

After any earlier readings, the normalized unitary-group vector
at the current shape is the unique line of characters
$\det^w\boxtimes\det^j$. For the transition append the last
coordinate wedge once. Its diagonal matrix coefficient on the
[radial slice](../recoupling/crossed-spectral.md#1-margins-lines-and-the-radial-coordinate)
is $\prod_i\sqrt{x_i}$. Multiplying the old line coefficient
by this factor expands in the new line coefficients with the
**squared** transition amplitudes since the components lie in distinct
orthogonal irreps, by Pieri. Both vectors in each coefficient
are the same, so no choice of their signs enters.

Write $J_l^D$ for the positive-leading orthonormal shifted Jacobi
polynomial of degree $l$ with weight $x^D$ on $[0,1]$. By the
radial determinant formula the line coefficients are positive
normalizing constants times
$$
 (\textstyle\prod_i x_i)^{|w-j|/2}
       \det[J_{n_i(j)}^{|w-j|}(x_l)]/\det[x_l^{p-i}] .
$$
When the exponent parameter increases use the expansion of
$J_l^D$ in weight $x^{D+1}$. Only degrees $l,l-1$ occur by
orthogonality. Their coefficients are exactly the stay and
move weights above, by the leading coefficient
$\sqrt{2l+D+1}\binom{2l+D}l$ and value $\sqrt{2l+D+1}$ at
one. When the parameter decreases use the transpose relation,
expanding $xJ_l^{D+1}$ in weight $x^D$. Expanding the determinant
gives the one-step product, times the ratio of old to new radial
normalizations. Those ratios telescope when conditioning on the
final peak. This proves the magnitude in (6).

### Relative and overall signs

Two legal paths that differ by moving one increment between
consecutive times have the same sign. To see this, the two
adjacent strips are in the determinant line for their two
V modes. Transferring one letter from the second strip to
the first annihilates the vector. Equivalently, project to the
strip characters of lengths $p+1,p-1$. The carrier $(2^p)$
of the original pair cannot contain a sign line of length
$p+1$.

Each strip selects one row of each mirror pair $i,2p+1-i$.
For two paths related by a move, the changed pair selects
opposite rows in consecutive strips, and the two orders differ.
Take the common test configuration with both rows in the first
strip and neither in the second. It is legal since the new
intermediate diagram is the union of the two old ones.
Only the two given predecessors on the paired support can
contribute. The overlap for moving row $r$ is nonzero and has
sign
$$
 (-1)^{\#\{\text{rows above }r\text{ in the enlarged first strip}\}
         +\#\{\text{rows below }r\text{ in the reduced second strip}\}} .
$$
Indeed in the singleton expansion the moving box is last in
the enlarged first strip and first in the old second strip.
The other orders coincide, canceling their inversion signs.
Increasing content orders a vertical strip from bottom to top.
The two candidate signs differ, because every mirror pair
strictly between these rows contributes two boxes and the
changed pair contributes one to the difference. Cancellation
therefore forces equal coefficient signs. To see that the move
graph is connected, record the time of adding each box in the final
$d$-wide lower rectangle. Times strictly increase along rows
and weakly increase down columns. In row-major order decrease
each time one unit at a time to its column number, preserving
all inequalities.

For the overall sign take the path completing the lower
left rectangle of width $d$ first, then the upper right
rectangle of width $b-d$. On these two consecutive blocks
projection of $J$ onto that grouped skew sector is a scalar
times the matching of the two internal tableaux to the left
and right parts of $(b^p)$. This follows from the two block
actions and rectangular duality. The scalar is **positive**.
Start with the two internal row readings and stably interleave
their rows, lower rectangle first within each row. In the
straight word the coefficient on row reading is positive because
every adjacent exchange is required to attain the target
number of inversions between blocks. On the skew word there
are $\binom p2 d(b-d)$ exchanges. The shortest horizontal
line requires exactly $d$ lower and $b-d$ upper boxes in
each row run, since every column is used at each step.
The minimum possible number of inversions on its support
is precisely that exchange count. Thus only the all-exchange
term can contribute to the overlap with that line and it has
positive coefficient. Intertwining the shuffle compares these
two positive overlaps, fixing the scalar. On the grouped
**column** readings the same scalar applies. Each full
vertical column contributes its increasing-content sign
$(-1)^{\binom p2}$, proving (6).

This reduction would permit direct erasure of the incoming
signed line with a sufficiently fast coherent preparation of
the walk. A determinant for its partition function alone does
not supply that circuit.

## Checks

The [tests](../../../tests/test_color_hahn.py) construct the embedding
by intertwining adjacent Young generators from the shortest line.
They compare the straight-word matrix with the independently
contracted permutation kernel, then compare both physical tables
entry by entry with two actual signed inversions. They include
unequal heights, non-extreme Hahn rows, and both parities of the
Ferrers sign. Separate tests check (5), its first moment, and every signed
incoming path coefficient in (6) for small examples.
