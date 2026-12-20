# Two square carriers on the half-filled grid

This is a proposal for a quasilinear **output frame** in the square
case of the [crossed factorization](../recoupling/square-recoupling.md).
The argument includes a weighted interlacing sampler and a relative
sign calculation. Both are needed even for coherent **preparation**
of the two seeded outputs. The analytic complexity estimates below
are research arguments. The [small checks](../../../tests/test_dense_carrier.py)
do not compile the fast circuit.

Let $\alpha=(d^d)$ and take all four outside labels
$R=S=\alpha=\beta$. Each signed axis has $d$ runs of length $d$,
V on one and H on the other. In the complete two-by-two arrangement
of chunks each axis has $2d$ runs of length $d$, so the binary table
is half filled. Here we work at the **last** open square, with two
old corners of shape $\alpha$. The conclusion applies only after
projecting to the indicated four carrier types. Equal run lengths
alone do not impose that promise.

The [ordinary row defect](defect-routing.md) of this open square is
$d^2$. In the selected carrier sector the channel label is a single
subdiagram $B\subseteq\alpha$, and the two signed output words have
a much smaller description. They are generated from two interlacing
arrays in $\widetilde O(d^2)$ gates and space at clean error
$\epsilon$. Tildes hide fixed powers of $\log(2d/\epsilon)$.
The [exterior Hahn block](../recoupling/crossed-hahn.md) between
compact channels already has such a bound. This leaves the
**input** frame of the last square and the other carrier sectors.
There is no improved unrestricted QFT exponent here.

## 1. A weighted pattern for the V output

Write $A_i=d-B_{d+1-i}$ and $T=(d+A_1,\ldots,d+A_d,B_1,\ldots,B_d)$.
These are exactly the output shapes and all couplings
$\alpha,\alpha\to T$ have multiplicity one by
[rectangle duality](../recoupling/crossed-hahn.md#1-statement).
The skew suffix $T/\alpha$ has two disconnected straight components,
$A$ in the upper right and $B$ in the lower left. Its seminormal action
still couples the two components.

Let $C:[\alpha]\to[T/\alpha]$ be the isometric suffix embedding.
Apply it to the ordinary column-reading tableau of $\alpha$. This
tableau spans the signed line of the $d$ consecutive V runs.
Inside $T/\alpha$, write $A_j,B_j$ for the component shapes after
$j$ runs. Every term has
$$
           B_{j,d+1-i}=j-A_{j,i}\qquad(1\le i\le d).            \tag{1}
$$
Indeed the first $jd$ letters have type $(j^d)$. The skew character
of the prefix is the product $s_{A_j}s_{B_j}$, by disjointness
of rows and columns. The coefficient of $(j^d)$ is one exactly
for (1), by the determinant pairing in dimension $d$. This argument
can be made separately for every prefix since the prefix shape
projections commute with its internal symmetric group.

Thus $\lambda^{(j)}=A_j'$ is an ordinary Gelfand–Tsetlin pattern
ending at $A'$, with a horizontal strip for each letter. Conversely
every such pattern gives a legal pair of V chains by (1). For each
box $b=(r,c)$ in $A'$ write $j(b)$ for its letter and
$\operatorname{ct}(b)=c-r$. The probability of the pattern is
proportional to
$$
 \prod_{b\in A'}\frac{1}{g_b(g_b+1)},\qquad
                g_b=3d-2\operatorname{ct}(b)-j(b).             \tag{2}
$$
For its signed amplitude use the positive square root with phase
$(-1)^{\sum_b j(b)}$ **in the transposed positive-strip coordinates**.
To return to V signed coordinates multiply by the parity of the
cell list in run order, each run sorted by increasing original
content, relative to global increasing original content with ties
broken by row. There is one overall sign per $T$ fixed in §2.

Here is a local proof of (2). Transposing with word parity twists
every Young generator by sign, as in the
[spin identity](square-batch.md#1-a-single-spin-rotation-exchanges-both-runs).
The transposed source seed is the row-reading tableau in a square.
It transforms as a determinant power under the commuting action
on the run alphabet. In particular adjacent-run raising kills the
image. Equivalently the two chosen source rows form a $2$-by-$d$
rectangle in the skew interval, with all columns forced, so the
raising matrix is zero on that source line. Raising is defined by
symmetrization of these two runs and intertwines with $C$.

Fix the endpoints of runs $j,j+1$. A free upper cell of original
content $x=d-\operatorname{ct}(b)$ and its free lower partner of
content $y$ have $x+y=j-d$, by (1) at $j-1$. Exactly one occurs
in the first run. The two terms of raising into the configuration
with both present come from exchanging this choice. At every other
free pair, content reflection and opposite occupancies give identical
products in the two coefficients of the spin identity. Forced
columns already cancel. With $g=x-y=2x+d-j$, the remaining factors
are $\sqrt{1+1/g}$ when the upper cell is first and
$\sqrt{1-1/g}$ when the lower cell is first. For a legal change
both coefficients are nonzero. Therefore the amplitudes must be
opposite in sign with squared ratio $(g-1)/(g+1)$. Equation (2)
has this ratio. All patterns are connected by legal single-letter
changes. For example, lower the letters in row order, left to
right, to the row number. The paired lower update stays legal by
(1). Since $C$ is isometric, some coefficient is nonzero and the
ratios determine the entire vector.

## 2. Comparing the two gauges

For the H seed use the construction of §1 on the transposed skew
diagram and twist back by word parity. A relative sign is essential.
The two incident output embeddings in the Hahn coefficient have
**the same** line convention. Their common overall sign cancels.

The following rule fixes both signs. For V let $a_i=A'_i$, for H
let $a_i=A_i$, padding to $d$. Define an ordinary test path $P$
by taking in run $i$ the first $a_i$ upper cells in column $i$
for V or row $i$ for H (in the component's own coordinates).
Use top-to-bottom order for a column and left-to-right for a row.
Then add one bottom box in each of the first $d-a_i$ rows for V,
or first $d-a_i$ columns for H, in that order. Write $P_B$ for
the resulting order of the bottom boxes alone. Set
$$
                e=\sum_{i=1}^d(i-1)(d-a_{d+1-i}).
$$
Choose the global sign giving $P$ sign $(-1)^e$ for H. For V
increase $e$ by $\binom{|B|}{2}$ and the inversion count of $P_B$
relative to column-reading order in $B$. These signs refer to the
**ordinary** paths. Multiply in each V run's usual internal
increasing-content parity when evaluating the test coefficient
in signed coordinates. All sign computations are sorts or scans
on $O(d^2)$ cells.

To verify the rule, project $C$ onto paths taking all upper cells
first. This is a map of $S_{|A|}\times S_{|B|}$ representations.
On the source it sees just prefix shape $A$. There it is a common
scalar times identity on $[A]$ and the following map on
$[\alpha/A]$. Rotate the suffix by $180^\circ$ and reverse its
order, obtaining a path of $B$. Then act by the longest permutation
on $[B]$. Rotation and order reversal together preserve the
seminormal differences and reverse the generator indices. The
longest permutation restores the indices, so uniqueness follows
from irreducibility.

Apply the stable shuffle moving the upper positions of $P$ first,
on both sides of the intertwiner identity. On the output, to
reach an upper-first path in this many adjacent swaps requires
every off-diagonal move. Indeed $P$ maximizes the upper count at
every position, by the strip width or height cap and the fixed
shape $A$. At run boundaries the upper count is at most
$\sum_{\ell\le i}a_\ell$, and within each run it increases at
most once per position. Equality at every position fixes the
component string. The shuffle preserves both internal orders,
and its off-diagonal entries are positive. On the source the
boxes of $A$ occupy exactly those same positions in the reading
tableau. Moving them first again requires every off-diagonal
move and has positive coefficient. All crossings are of
incomparable boxes since $A$ occupies an order ideal.
The source bottom word after rotation and reversal is the
ordinary reading tableau of $B$. These observations also show the
common scalar is nonzero, since §1 gives $P$ nonzero weight.

For H the longest permutation sends the reading tableau to the
positive strip line for reversed row lengths, with sign $(-1)^e$.
To see this, first reverse inside rows, which acts trivially,
then reverse the order of the runs by stable exchanges. For any
ordering of the row lengths the unique strip line has each run
occupying the first columns up to its length. In every column,
the total height forces exactly these choices, starting from the
leftmost column. Move the last run of the remaining decreasing
list to its front, freeze it, and repeat on the suffix. During
a swap of lengths $a\ge b$, every preceding length is at most
$b$ or at least $a$. Thus columns $b+1,\ldots,a$ start at the
same height. The $b$ forced columns each contribute a minus sign
in the spin formula. All free cells are in the longer run and
form a row, so the remaining rotation contributes no sign after
its scalar correction.
Summing over pairs gives $e$. For V transpose $B$, apply the H
rule, and restore the parity of the longest permutation and the
path parity relative to the initial column-reading word.
This proves the common-sign convention.

## 3. The conditional law on one interlacing row

For a shape $\lambda$ of length at most $j\le d$ and width at
most $d$, let $P_j(\lambda)$
denote the product in (2) with every letter set to $j$, and $Z_j$
the total mass of patterns ending there. Define
$$
  x_i=\lambda_i-i,\qquad
  Q_j(t)=t(3d-j-1-t).
$$
Then $Z_j/P_j$ is a constant depending only on $d,j$ times the
positive Vandermonde in the $Q_j(x_i)$. For the induction,
a predecessor $\mu$ has $x_{i+1}<y_i=\mu_i-i\le x_i$. Put
$a=3d-j$. Telescoping along a row gives
$$
 \frac{P_{j-1}(\mu)}{P_j(\mu)}
        =\prod_{i=1}^{j-1}\frac{a-2y_i}{a+2i}.
$$
Consequently the predecessor distribution is proportional to
$$
               \prod_i w(y_i)\ \big|\Delta(q(y))\big|,
       \qquad w(t)=a-2t,\qquad q(t)=t(a-t).                  \tag{3}
$$
Write $u_t=Q_j(t)$. For polynomials $f$ of degree at most $j-1$,
$f(u_t)-f(u_{t-1})$ runs through $w(t)$ times all polynomials
in $q(t)$ of degree at most $j-2$. Indeed $u_t-u_{t-1}=w(t)$,
and after division the polynomial is invariant under $t\mapsto a-t$.
The degrees are triangular with nonzero leading terms. Summing
the determinant in (3) over the independent intervals thus gives
the determinant of consecutive differences of powers at the cut
points. Adjoining the constant column recovers the claimed
Vandermonde. The induction starts at $j=1$.

Reverse the cuts into increasing order $x_0<\cdots<x_m$, $m=j-1$.
Let $I_i=(x_{i-1},x_i]\cap\mathbb Z$ for $1\le i\le m$.
There are $O(d)$ sites in total. With $\ell_h$ the Lagrange
polynomials of the $m+1$ nodes $u_{x_h}$ define
$$
       F_i(z)=\sum_{h\ge i}\ell_h(z),\qquad
       K(t,i)=F_i(u_t)-F_i(u_{t-1}).
$$
The row sum over $I_k$ is the coordinate row $e_k^\top$.
The polynomial observation above gives the **normalized** joint
law $\det K[y,:]$, choosing one site per interval in order.
It is proportional to (3) and its total is one. In particular,
after a prefix of choices, the conditional probability at site
$t$ in the next interval $i$ is the pivot at $(t,i)$ of the
remaining Schur complement. Sum over the unused later intervals
to see this, replacing their rows by coordinate rows.

## 4. Scaling works even for rare branches

For $\Pi(z)=\prod_h(z-u_{x_h})$ put
$$
      c(t)=u_{t-1}+\tfrac12,\quad D(t)=|\Pi(c(t))|,\quad
      D_i=|\Pi(c_i)|,\quad
      c_i=c(t_i^*),\quad t_i^*\in I_i .
$$
Choose $t_i^*$ maximizing $D(t)$ in $I_i$ up to a factor of two,
using a scan of approximate log values. Use the scaled matrix
$M(t,i)=K(t,i)D_i/D(t)$. Probabilities are recovered from its
pivots by multiplying by $D(t)/D_i\le 2$ in the pivot interval.
Scaling each **site** separately matters if an interval is wide.

Here and below $P$ denotes a fixed polynomial bound in $2d$,
which may increase between estimates. For $t\in I_k$,
$$
           P^{-1}\le
   \frac{\prod_{\ell\ne k}|q(t)-r_\ell|}{D(t)}
           \le P,\quad
        r_\ell\in[q(\min I_\ell),q(\max I_\ell)].            \tag{4}
$$
Indeed moving each root to the leftmost site costs at most a
polynomial in the product. On each side of $q(t)$ the distance
intervals are disjoint between $1$ and $O(d^2)$, so all ratios of
far to near distances telescope. Write $b_\ell=x_{\ell-1}+1$.
The factors with roots at the leftmost sites are
$|t-b_\ell|(a-t-b_\ell)$. Replacing $q(t),q(b_\ell)$ by
$u_{t-1},u_{b_\ell-1}$ increases the last factor by one, costing
at most a polynomial by distinct positive integer spacing. The
half shift costs at most a polynomial by the same harmonic estimate.
The two remaining factors in $D(t)$ are between $1/2$ and
$O(d^2)$. Also $|\Pi(u_t)|,|\Pi(u_{t-1})|\le P D(t)$.
For the first of these bounds shift the factors at $u_{t-1}$
one integer step in $t$, using the same products of distinct
integer distances and keeping any exact zeros.

Consider polynomial functionals $L_i f=\sum_{t\in I_i} w(t) f(q(t))$
on degree $<m$. Replace any subset of them by
$w(y_i) f(q(y_i))$ for arbitrary allowed $y_i$. The resulting
system is invertible by the positive Vandermonde sum. Its cardinal
polynomial for $i$ has one root in the convex hull of each other
interval, since the corresponding weighted sum vanishes.
By (4), its unnormalized absolute value at $q(t)$ for $t\in I_k$
is at most $P D(t)$, even for $k\ne i$ by exchanging the one
omitted factor. For $k=i$ it is also at least $D(t)/P$.
It has constant sign on $I_i$. Thus normalization costs a divisor
between $D_i/P$ and $P D_i$ for an unreplaced functional, or
between $D(y_i)/P$ and $P D(y_i)$ for a replaced one.

These observations imply three uniform estimates.

* The scaled entries have magnitude at most $P$.
* For **any** set $J$ of intervals with chosen sites, the square
  block $M[y_J,J]$ has inverse norm at most $P$. Indeed changing
  from the original functionals to the replaced ones gives $K$
  on the chosen rows and the identity on the rest. The inverse
  block is obtained by applying original functionals to the new
  cardinal polynomials. The two scale factors cancel the bounds
  just computed.
* Schur complements and the inverses of their chosen principal
  blocks are bounded by $P$, by the block inverse formula. In
  particular scaled pivots are bounded below by $1/P$.

All these estimates persist up to constant factors under entrywise
error $1/P'$ for a sufficiently large fixed polynomial $P'$,
by the inverse perturbation identity. For the final precision one
can demand any smaller error. No branch needs a lower bound on its
unscaled probability.

## 5. A fast representation of the matrix

Here are details for constructing the entries on the diagonal
intervals and low rank factors across each ordered split. The
target entry error is $2^{-L}$ with $L$ at least a large multiple
of $\log(2d)$ and ultimately polylogarithmic. All estimated ranks,
bits and work per site per level are polynomial in $L$.

**Avoiding cancellation.** Summing unscaled Lagrange coefficients
may require very high precision. Instead for $v=u_t$ or $u_{t-1}$
use
$$
 F_i(v)=\mathbf 1_{v>c_i}+
 \frac{1}{\pi}\Re\int_0^\infty
 \frac{\Pi(v)}{(c_i+\mathrm i y-v)\Pi(c_i+\mathrm i y)}\,dy . \tag{5}
$$
Closing the upward vertical line to the right gives the formula
from the residues at $v$ and at all nodes to its right. At a node
use the displayed expression with zero numerator. Under row and
column scaling the two product factors in the integrand have
magnitudes at most $P$ and $1$. The indicator difference appears
only at $t=t_i^*$ and there its scaled value is one.

**Quadrature.** Truncate at a power of two $H=2^{O(L)}$.
Above $H$ the scaled integrand is bounded by $P/y^2$ using a
single factor of $\Pi$ in addition to the Cauchy denominator.
Use dyadic panels $[s,2s]$ starting at $s=1/32$ and one initial
panel $[0,1/32]$. On a dyadic panel put
$$
 \delta_h=c_i-u_{x_h},\qquad
 B_s=\sum_h\frac{s^2}{\delta_h^2+s^2},\qquad
 \sigma_s=\sum_h\frac{\delta_h}{\delta_h^2+s^2}.
$$
For $B_s>C L$ discard the panel, since
$D_i/|\Pi(c_i+\mathrm i y)|\le \exp(-B_s/2)$ for $y\ge s$.
A constant additive slack in this comparison is harmless.
For all retained panels interpolate the integrand **times**
$\exp(\mathrm i\sigma_s y)$, then integrate the polynomial
against $\exp(-\mathrm i\sigma_s y)$. This frequency correction
prevents a cluster of distant nodes from causing rapid oscillation.

For clarity, on the complex disk $|y-3s/2|\le s$ the compensated
scaled integrand has modulus at most $P\exp(O(B_s))/s$.
For $|\delta_h|<4s$ there are at most $17B_s$ factors, each
bounded by a constant including its compensation, since
$\Re y\ge s/2$. For each remaining factor the logarithm of
$$
     \frac{\delta_h}{\delta_h+\mathrm i y}
          \exp\big(\mathrm i y\delta_h/(\delta_h^2+s^2)\big)
$$
is $O(s^2/\delta_h^2)$ by cancellation of the linear term.
The Cauchy denominator has modulus at least $s/2$.
On the initial panel use the same compensation at $s=1/32$.
There $B_s=O(1)$ by half-integer spacing, and a disk of radius
$s$ about the midpoint avoids all poles.

Taylor truncation on half the disk therefore gives uniform
error $2^{-\Omega(L)}/s$ in degree $O(L)$, with adjustable
constants. Interpolate instead at Chebyshev roots. Each discrete
cosine coefficient is bounded by twice the largest sample, so
interpolation increases the error by at most a linear degree
factor. Integrated weights depend on $i$ and the panel alone.
They have sum of absolute values $O(s L)$, by that same bound
on arbitrary sample values. They can be computed using monomial
moments on $[-1,1]$. For scaled frequency of magnitude at most
one use a convergent exponential series. Otherwise integrate by
parts, with at most a factorial loss in precision through degree
$O(L)$. Basis conversion and all trigonometric evaluations need
only $\operatorname{poly}(L)$ bits, since $s|\sigma_s|\le d$
and all panel scales have $O(L)$ bits. This proves the stated
accuracy by increasing constants in all truncations.

**Batched arithmetic.** All $\Pi$ values are computed as log
magnitudes and phases, with exact coincidence flags for real nodes.
Compute $B_s,\sigma_s$ from the same reciprocal sums at
$c_i+\mathrm i s$. For completeness, group the real source
coordinates $u_{x_h}$ by a dyadic tree on an integer range
$O(d^2)$. Store sums of centered, width-normalized powers through
degree $O(\operatorname{poly}(L))$ in each occupied box. For
every target, descend only through boxes with horizontal distance
less than four widths. There are constantly many such boxes per
level. In far boxes expand the complex log and reciprocal about the
center by geometric series, with ratio at most $1/4$, treating
singletons directly. The log can use the upper-half-plane branch
and the real limiting value. Sum phases modulo $2\pi$ after
addition. At each public level, sort and join the requested boxes
with the moment records as in the
[log potential calculation](../induction/time-cuts.md).
There are $O(d\operatorname{poly}(L))$ records in total up to
logarithms, including all quadrature nodes. Differences of logs
are used before exponentiation. Exponentially small factors may
be rounded to zero at the allocated absolute error. A constant
factor approximation to the maximum defining $D_i$ suffices, so
the maximizing index can be chosen deterministically on rounded
values.

**Rank across a split.** Equation (5) now uses only a polynomial
in $L$ number of weighted Cauchy terms per column, with source
factor $\Pi(v)/D(t)$ and column factors including $D_i/\Pi(z)$
and quadrature weights. For an interval cut $x_k$, the row
coordinates $v$ on one side and the real parts $c_i$ on the other
are separated by $u_{x_k}$. Group $|v-u_{x_k}|$ into dyadic
annuli and a singleton at zero. Expand $1/(z-v)$ in the row
coordinate about each annulus midpoint, using normalized powers.
The ratio is at most $1/3$ and the denominator is separated by
at least $1/2$. Truncation through $O(L)$ terms gives entry
error $2^{-L}$ after allowing for $H$ and the polynomial
prefactors. This gives rank $\operatorname{poly}(L)$ in both
directions with factors bounded by $2^{O(L)}$. Take real and
imaginary parts separately. Each factor list is generated by
scans of its own side. The diagonal column within each interval
is evaluated directly by (5) at all its sites.

## 6. Adaptive elimination and erasure

It remains to account for the fact that **each pivot row is chosen
coherently**. The following recursion uses no free indexed access.

Bisect the public integer range of the sites. At most one interval
can straddle the middle. Separate it as a single middle child,
with all sites belonging to that interval. Pass the other intervals
to the left and right children in the corresponding half ranges.
Continue only on these two sides. Every internal node of public
width $s$ has room for $s$ sites and $s$ intervals. Mask all empty
slots, and use a length-$s$ scan for the middle child even if
there is no straddling interval. This costs $O(d\log(2d))$ slots
over the whole tree. The pairwise off-diagonal blocks for these
at most three children have the factorizations of §5, extended
by zero outside the particular block. Their sum and the children's
internal matrices give a hierarchical approximation $\widehat M$
of $M$.

At a node let $U,V$ stack, respectively by columns and rows, all
the factor pairs of its strict ancestors. Restrict to the node's
sites and columns. The number of stacked coordinates is
$\operatorname{poly}(L)$. The residual matrix at entry to the node
is its internal approximation plus $U G V$, for a small square
matrix $G$. Initially the stack is empty. Append this node's
off-diagonal pairs, enlarging $G$ by an identity block.
For an already processed set of children let $P$ collect their
chosen sites and corresponding intervals. The update uses only
the smaller matrices below.

For each child in order, pass the current $G$ to the child and
let $C$ be its incoming residual on the rows it will choose and
all its columns. The child returns
$\Gamma=V_{\rm child} C^{-1} U_{\rm chosen}$. Here $V$ is
restricted by columns and $U$ by chosen rows. After each return
update
$$
                       G\ \leftarrow\ G-G\Gamma G .
$$
This is exactly Schur elimination since the two off-diagonal
blocks go through the stacked coordinates. To return the
parent's own $\Gamma$, combine the first two child summaries by
$$
        \Gamma_{12}=\Gamma_1+
              (I-\Gamma_1 G_0)\Gamma_2(I-G_0\Gamma_1)
$$
with $G_0$ the enlarged matrix before either child.
This is the block inverse identity. Apply it once more if there is
a third child, and discard the coordinates appended at this node.
At a single interval compute all pivots by scanning its sites,
form the probabilities as in §4, and prepare the positive square
roots with a binary sum tree. The selected site gives the
one-dimensional inverse in $\Gamma$. Thus all dense
multiplications outside site scans are of polylogarithmic order.

Here is a precision argument to keep the adaptive dependency from
incurring a precision cost linear in the number of intervals.
First compare exact elimination on $\widehat M$ with exact
elimination on $M$ **on the same prefix**, using §4. Each pivot
changes by at most $P 2^{-L}$. Clip any small negative
probabilities to zero and renormalize at every interval.
For the implementation of $\widehat M$ put $W=2^{\operatorname{poly}(L)}$,
increased as needed by fixed powers. Every exact incoming $G$
is bounded by $W$. In fact on its stack it equals
$$
            I-V_{\rm past}\widehat M_{\rm past}^{-1}U_{\rm past},
$$
where the past comprises all earlier chosen sites and intervals,
and the extended factor pairs vanish outside their own nodes.
This follows by induction from the update. All inverse bounds
come from §4. The same bounds hold for each exact child summary,
using the inverse of the corresponding residual.

For any fixed sequence of later choices, the exact map from an
incoming $G$ to a whole subtree summary is Lipschitz with constant
at most $W$ in a ball of radius $1/W$ about the true input.
Indeed its chosen residual changes linearly by $U\,\delta G\,V$,
and §4 and the inverse perturbation identity apply to the whole
chosen block. The same argument applies to the pivot at any
descendant, by eliminating its preceding chosen rows in a single
Schur complement. These bounds refer to fixed branches, so they
are independent of rotation angles.

At each internal node compare the rounded and exact evaluations
one child at a time. An earlier child's error perturbs the next
incoming matrix by at most a fixed power of $W$ times that error
plus local roundoff. The next child's **exact** map on this
perturbed input costs only its whole-subtree Lipschitz factor.
Its own implementation error adds to this bound. There are at
most three children. Induction therefore gives an error at most
$W^{O(\log(2d))}$ times the local roundoff for all summaries
and pivots. To stay in the stated balls one may allow input
perturbations $W^{-C(h+1)}$ at a subtree of remaining height
$h$, with $C$ sufficiently large, and choose the local roundoff
smaller than $W^{-C'(\log(2d)+1)}2^{-L}$ for larger $C'$.
Children have the larger allowed input radius. All intermediate
arithmetic still uses $\operatorname{poly}(L)$ bits.

The total probability error at one interval is at most
$P 2^{-L}$ including rounding. The vector error of the prepared
positive square roots is bounded by its square root. Each
controlled preparation acts on fresh zero wires, so a hybrid over
all $O(d^2)$ interval choices suffices for entangled inputs.
Binary tree rotations can use the same precision, with exact
zero tests on rounded masses and arbitrary angles for zero
subtrees. Allocate inverse polynomial error in $d,1/\epsilon$
to each synthesized rotation and take
$L=C\log(2d/\epsilon)$ for large enough $C$.
Keep the deterministic arithmetic history, then reverse it
using the chosen sites as controls, omitting the completed
preparation rotations and retaining the sites. In particular
there is no repeated inversion of the child circuits. Each
row costs $\widetilde O(d)$ gates and space. Convert the resulting
patterns to the two signed chains by (1), transposition, and
sorting. These are reversible using the upper shapes in each
orientation. The final cost is $\widetilde O(d^2)$.

## 7. What remains

For these four carrier types, §2 fixes the relative output sign
needed to combine the compact Hahn transform with the physical
signed output. The input map still uses
[the matching intertwiner](../recoupling/square-recoupling.md#the-two-frames).
In particular a table of equal margins can have components in many
other carrier types. A circuit changing the entire table basis
cannot substitute this state preparation for its missing input
frame. The argument also uses disjoint complementary rectangles
at every prefix. For general outside shapes the LR spaces need
not be lines and the reflected pairs used in §1 need not exist.

The tests compare ordinary skew Young generators with both
predicted seeds by their full Jucys–Murphy spectra through $d=3$,
including a reduced-word check of the relative sign. Other checks
compare (3) with direct weighted pattern sums, the contour with
explicit interpolation, and the recursion with a dense inverse.
The latter uses uncompressed small factors. A 70-cut example
with one wide interval also compares the compensated dyadic
quadrature at fixed degree with exact rational interpolation
after scaling. It evaluates the oscillatory polynomial moments
in a Legendre basis using spherical Bessel functions. Low-rank
truncation, fixed-point arithmetic and the final synthesized
circuit remain to be tested.
