# Complementing an entire open mixed rectangle

15 December 2026. The [closed complement identity](../recoupling/square-gaussian.md)
extends to the complete open signed growth grid, including both old
chains and a coherent internal matching. The proof requires no forced row,
column or corner. The transform can be run on the
complementary margins alone. This gives a power saving over the
$K^3$ mixed-cell count on the following family.

* There are $K$ vertical and $K$ horizontal runs. Both old exterior
  endpoints are inside a $2K$-by-$2K$ square. The available frame
  has offsets $P,Q=O(K)$ as defined below.
* The **sum** of the deficits of all runs from their frame capacities
  is at most $D=O(K^{2-\delta})$, with $0<\delta\le1$ fixed.
* Using the [three-halves schedule](three-halves.md), §2
  gives $\widetilde O(K^2+KD)$ gates in either direction.
  The [rounded endpoint algorithm](open-round.md) further
  reduces this to $\widetilde O(K^2+KD(D/K^2)^{1/12})$ under
  its additional interval and preparation hypotheses. At
  $D=O(K^{3/2})$ the respective costs are $\widetilde O(K^{5/2})$
  and $\widetilde O(K^{59/24})$. Both estimates cover every legal
  input for the given margins and endpoints, including clean
  workspace at error $\epsilon$. Tildes suppress fixed powers
  of $\log((K+2)/\epsilon)$.

Section 3 gives dense margins $2K-r$ with arbitrary missing entries
up to degree $r$ in every row and column. There are old boundary
sectors with two independent regular skew representations. The
estimate does not cover typical half-filled margins. In particular
it does not improve the unrestricted QFT exponent.

## 1. An exact change of the two boundary bases

Use [star-last mixed cells](band-grid.md#3-crossing-a-rectangle-with-an-open-boundary).
The $p$ V runs have final lengths $h_i$ and the $q$ H runs have
final lengths $k_j$. The southwest and northeast shapes are $R,S$.
The input consists of a binary table $C$, a V chain from $\kappa$
to $R$ and an H chain from $\kappa$ to $S$. Put
$r_i=\sum_j C_{ij}$ and $a_i=h_i-r_i$. Thus $a_i$ is the incoming
V length. The output consists of a V chain from $S$ to $T$ and
an H chain from $R$ to $T$.

Choose any offsets $P\ge S_1$ and $Q\ge\ell(R)$, with empty
width zero. For the shape $\lambda$ at grid vertex $(i,j)$ define
$$
 (\lambda^*)_b=P+i-\lambda_{Q+j+1-b},\qquad 1\le b\le Q+j.     \tag{1}
$$
Use zero padding and omit trailing zero parts. All shapes fit,
since the width increases by at most one per V step from the
top boundary and the height by at most one per H step from the
left boundary. Denote the input and output labels obtained by
this rotation of the complement by $x^*,y^*$, also changing
$C$ to $1-C$ on the input. The complementary problem has
$$
 h_i^*=Q+q-h_i,\qquad k_j^*=P+p-k_j,\qquad
 N^*=(P+p)(Q+q)-N,\quad N=|R|+\sum_j k_j.
$$
A V step at column $j$ selects exactly the previously unselected
rows, in reverse order, among $Q+j$ rows. Its accumulated length
is therefore $Q+j$ minus the original accumulated length, so the
new hits are precisely the complemented bits. The H assertion
follows by transposition. Since $S^*_1\le P$ and $\ell(R^*)\le Q$,
the same argument works in reverse on **all** labels. This is a
bijection at every cut. We need an ambient cap only for the
chosen orientation. Empty runs are allowed. If $D=0$ that
orientation is the identity on its sole possible path, so skip
the extraction calls. With no runs on one whole axis there are
no cells and the products below are empty.

Write $b(\lambda)=\sum_t t\lambda_t$ with one-based indices.
The full matrix identity, including the gauge, is
$$
 G^*_{y^*,x^*}=(-1)^{E_{\rm in}(x)+E_{\rm out}(y)}G_{y,x},      \tag{2}
$$
where
$$
 \begin{aligned}
 E_{\rm in}&=p\big(qQ+\tbinom q2\big)+b(R)-b(\kappa)\\
    &\quad+\sum_i\left(qh_i+(Q+1)r_i
                  -\tbinom{h_i+1}2+\tbinom{a_i+1}2\right),\\
 E_{\rm out}&=b(T)-b(S).
 \end{aligned}
$$
In particular the phase involving the unknown matching can be
applied before consuming it. No auxiliary copy of any hit survives.

**Proof.** For one cell let $I=P+i$, $J=Q+j$ and write $s=C_{ij}$,
$t=a_i+\sum_{c\le j} C_{ic}$. Use indicators $e_b,f_b$ of the
incoming and outgoing vertical selections in the physical rows.
The full interlacing matrix has $J$ pole rows and $J-1$ finite
columns plus the final star. In increasing content order its
determinant is $(-1)^{J-1}$. As in the
[closed minor proof](../recoupling/square-gaussian.md#a-signed-complement-identity-without-a-choice-of-gt-gauges),
keep ties as forced or blocked wires with their limiting signs.
Equation (1) reflects the finite coordinates about $(I-J)/2$,
reversing their order and negating finite Cauchy entries.
Jacobi's complementary-minor identity gives the determinant
sign and the selected position sums. The latter have parity
$t+\sum_b b(e_b+f_b)$. Reversing the remaining $J-t$ rows and
$J-t-1+s$ finite columns and negating the finite entries adds
$(J-t)s$ modulo two. Hence the local exponent is
$$
              J-1+t+(J-t)s+\sum_b b(e_b+f_b).
$$
This argument needs only the vertex boxes, regardless of how
their boundary data were reached. Weighted incidences on internal
V edges occur twice. The two open sides leave
$b(R)-b(\kappa)+b(T)-b(S)$. In a row whose hits occur at
$j_1<\cdots<j_{r_i}$,
$$
 \sum_j t=q a_i+\sum_u(q-j_u+1),\qquad
 \sum_j(J-t)s=\sum_u(Q+j_u-a_i-u).
$$
Adding cancels every hit location, giving the row term of (2).
All histories for a matrix element therefore have the same sign.
The identity holds after summation, including destructive interference.

## 2. Paying for the smaller active problem

The cost argument applies to either encoding. Let the ambient
cap be $O(K^2)$ and the sum of both active margins be at most
a public $D=O(K^2)$. For the complemented grid this sum is
$\sum_i h_i^*+\sum_j k_j^*$. Each hit contributes to both sums.
The exact identity in §1 is independent of the following circuit
hypotheses. To get the $\widetilde O(K^2+KD)$ bound, extract
representations only on these **active** totals, retaining the
action on the pending positions.

1. Expand the two signed edges and their signed matching orbits
   to the singleton frontier using [the open-boundary conversion](band-grid.md#3-crossing-a-rectangle-with-an-open-boundary).
   A dense original table takes $O(K^2)$ bits. Each run length is
   bounded by its final margin. To avoid padding every run to the
   common maximum, sort run slots by margin on each side and assign
   capacity $\lfloor D/i\rfloor$ to rank $i$. This is register
   layout only. Restore the physical order before any action.
   The margins are unchanged external controls. The harmonic sum
   gives $\widetilde O(K^2+KD)$ work even at the original
   $\widetilde O(K)$ per-letter conversion charge. Empty slots
   and shape interfaces cost at most $\widetilde O(K^2)$.
2. Extract the carrier of **each entire active axis**, using one
   chunk of cap $D$ on each side. For a permutation $g$, relabel
   pending endpoints and act on the exposed old skew word by
   $\operatorname{rank}_{gU}g\operatorname{rank}_U^{-1}$, with
   $U$ the unmatched positions of this axis. Prepare ranks by sorting
   the matching, and call the controlled skew action on its variable
   length. Both sides intertwine by the [cut identity](band-grid.md#action-of-a-whole-band-at-a-cut).
   It applies to arbitrary old endpoints by completing the open
   grid with any fixed exterior straight paths. No such paths
   are needed in the circuit. The costs for one extraction or
   restoration are bounded by a constant number of
   $P_{O(K^2)}(D)$ and $F(D)$ calls and the boundary conversion.
   By [the uniform action and full bounds](three-halves.md),
   the costs are $\widetilde O(K^{3/5}D^{6/5})$ and
   $\widetilde O(D^{3/2})$, respectively. Both fit
   $\widetilde O(KD)$ since $D=O(K^2)$. The coherent
   variable-length padding can enlarge the ambient cap by $O(D)$.
3. Save the two carrier indices and shapes. Seed each carrier in
   row order and apply the [complete-row bands](band-grid.md#1-why-complete-rows-are-useful)
   on dyadic row intervals $[2^j,2^{j+1})$. There is no
   across-chunk regrouping with one chunk. Each band consists of
   complete rows of a single straight diagram, even if there are
   arbitrarily many copies of the carrier. At a band pair use H
   on the smaller row-index band and V on the larger, changing
   the seed by extraction at the common cut as needed. The product
   of the run-count caps at indices $j\le k$ is at most
   $2^j\lfloor D/2^k\rfloor\le D$. Apply the
   mixed cells with charge $\widetilde O(K)$ each and pay
   $\widetilde O(K^2+KD)$ for each boundary conversion and
   the corresponding matching data. A current band pair needs
   only its own dense internal table of at most $D$
   entries. Other pending hits stay in a sparse matching.
4. Restore the seeds, reinsert the saved carrier indices on the
   outgoing skew words, and compress back to the original signed
   basis. All changes of index were on the standard representation
   factors, so the argument is the identity on multiplicity factors
   during reseeding. The intervening grid still performs the full
   change between the two actual multiplicity spaces. There is no
   projection loss, assumption of prescribed input sectors, or
   call for each possible size. There are $O(\log^2(2+D))$
   band pairs. These calls use the established cost envelopes
   directly, so this logarithm is paid once. Telescoping clean
   errors over the polynomial number of calls suffices.

This uses the existing band and exterior compiler claims as
subroutines. There is no recursion at the original ambient scale
introduced by the reduction. Equations (1)–(2) require only
$O(K)$ boundary shapes of $O(K)$ rows and the $K^2$ bits, plus
logarithmic arithmetic. Choose the smaller of the two active
totals when available. If this choice varies coherently use a
common public cap for the smaller total and two controlled branches.

## 3. A dense example without deterministic boundary strips

Take $p=q=P=Q=K$. Choose the original $R,S$ by (1) so that
$R^*=S^*=\Lambda=(K,K-1,\ldots,1)$. Every original run has
length $2K-r$ and every complementary run has length $r$, for
$1\le r\le K/4$. **Every** binary missing-entry table with
row and column degrees at most $r$ occurs. In fact, given such a
table of mass $z$, put $L=Kr-z$. Remove $L$ cells of $\Lambda$
starting at the outermost antidiagonal, reading each antidiagonal
from top to bottom. This is a legal deletion order. Reverse it
to get a path from a common $\kappa^*$ to $\Lambda$.

The first $2r$ antidiagonals contain at least $Kr$ cells. Within
one antidiagonal no row or column repeats. Between consecutive
antidiagonals of lengths $m,m-1$ the repeat distances are $m$
in a row and $m-1$ in a column. Thus every consecutive segment
of at most $r$ cells uses distinct rows and columns. Cut the path
at lengths $r$ minus the row degrees for one chain and $r$ minus
the column degrees for the other. Both are legal. This proves
the assertion without fixing either the hit count or its positions.
For $r\mid K$, just putting an arbitrary permutation in every
$(K/r)$-square of an $r$-by-$r$ subdivision already gives
$((K/r)!)^{r^2}$ different tables.

On a degree-$(r-1)$ regular missing-entry table the old strips
in the complementary problem all have size one. The two incoming
paths can independently use **any** ordering of the $K$ outer
cells. Each skew representation is regular, by the skew Schur
function of $K$ disconnected singleton cells, so there are
irreducibles of unbounded multiplicity. This is not an embedding
of a single closed calculation with forced strips on the perimeter.

Here $D=2Kr$. Taking $r=\lfloor\sqrt K\rfloor$ for large $K$
gives $\widetilde O(K^{5/2})$ by §2 and
$\widetilde O(K^{59/24})$ by [the refined bound](open-round.md).
The width of the complementary staircase is still $K$.
For $r$ proportional to $K$ the cost argument no longer saves
a power. No sub-three-halves result for general margins follows.

[Finite checks](../../../tests/test_open_window.py) compare both signed
sweeps, including a 135-dimensional open example with possible
hit counts one through four, in three cell orders. They also
check surjectivity on a small complementary input basis and the
antidiagonal construction for varying degrees. The
[reference](../../../experiments/open_window.py) uses the actual exterior
cells. It does not compile the reseeded circuit.

## 4. Why sparse active transforms alone stop at middle density

For even $K=2m$, take the closed grid with every margin $m$.
There is an output basis vector whose inverse has exactly
$L=\binom Km^m$ equal-magnitude entries. Its V prefix after
each pair $2j$ is $(j^K)$. The intervening shapes are forced
by adding the top $m$ cells first. The H prefix at $j$ is $(m^j)$.

Indeed use the [closed exterior model](../recoupling/square-recoupling.md#closed-case-and-particlehole-symmetry).
On row pair $2u-1,2u$ take the coefficient of $t^m$ in
$$
 \bigwedge_{c=1}^{K} ((e_{2u-1}+t e_{2u})\otimes f_c).
$$
It transforms by the determinant on the column colors, and is flat
up to signs on all ways of splitting the columns equally between
the two rows. Wedge these states on disjoint pairs. Every first
$j$ pairs transform by the $j$th determinant power, giving V
prefix $(j^K)$ by skew Howe duality. The final rectangle and
column weights force the H chain. This identifies the normalized
product with the single asserted output line and proves the claim.
The [forced frame](../recoupling/square-gaussian.md#any-number-of-holes-in-a-framed-core)
with $K$ extra runs on each side carries the same example to a
genuinely open grid with two nonempty incoming chains.

Suppose a reduction uses arbitrary computational basis permutations,
diagonal phases and bypass registers, active open transforms of
total letter caps $D_1,\dots,D_t$ in polynomial ambient size,
and $g$ other gates of constant arity. Use ideal active calls
on their legal label spaces, with any unused codes bypassed.
An active call or its
inverse multiplies support by at most $K^{O(D_i)}$. At fixed
exterior labels, list its active boxes in order and name each
match by its two positions. These data determine the internal
boundary label. A call on zero letters is a permutation. Hence
the inverse on the displayed input has support at most
$2^{O(g+\log K\sum_iD_i)}$. Clean error below a fixed constant
less than one requires support at least a constant times $L$.
Thus $g+\log K\sum_iD_i=\Omega(K^2)$. In particular, with
$o(K^2)$ additional mixing gates, a cost estimate charging $K$
per active letter cannot by itself save a power over $K^3$.
This constrains that accounting strategy, not the unrestricted
gate complexity. The tests verify the flat row through $K=4$
and include the zero and full complementary margins.
