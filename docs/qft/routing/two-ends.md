# Following particles from the top and holes from the bottom

Choose independently for each V run whether to follow its particles
or its holes. The key is to index a partition's excess above a
rectangle from the **top**, and its shortfall from the **bottom**.
The bottom index moves as each H strip enlarges the available
height. This avoids copying a whole jagged profile at every step.

Use the [open signed grid](open-window.md) with southwest and
northeast shapes $R,S$, $p,q\le K$ runs, $Q\ge\ell(R)$ and
$L=Q+q=O(K)$. Assume polynomially bounded coordinates. Color V run
$i$ by $a_i=0$ for particles or $1$ for holes, and put
$$
 d_i=|h_i-La_i|,\qquad D=\sum_i d_i,\qquad
 b_i=b+\sum_{t\le i}a_t,\quad b\ge0.
$$
The baseline $b$ is a polynomially bounded integer. At vertex
$(i,j)$ use height $n_j=Q+j$ and potential
$$
 \Phi_{ij}(\lambda)=\sum_{r=1}^{n_j}|\lambda_r-b_i|.
$$
Shapes are zero padded. Let $A$ be a public cap on
$D+\max(0,\Phi_{0q}(S)-\Phi_{p0}(R))$, truncated at $K^2$ if
necessary (then use the ordinary full arrays and $O(K)$ modes
per cell). Under the [batched moment and walk construction](dense-flow.md#3-querying-large-interlacing-lists-without-expanding-them),
a proposed clean circuit in either direction costs
$$
 \boxed{\quad\widetilde O(K^2+KA)\ \text{gates},\qquad
               \widetilde O(K^2)\ \text{live qubits}.\quad}       \tag{1}
$$
The logarithms are in $(K+2)/\epsilon$ with operator error
$\epsilon$ on the promised input including references. The colors,
margins and endpoints can be coherent controls.

For empty endpoints take $b=Q=0$. The extra term vanishes and
$D=\sum_i\min(h_i,q-h_i)$ with the cheaper color choice. This
works even for interleaved long and short runs. For example, take
$K$ even, $p=q=K$, V lengths alternating $K-1,1$ and all H
lengths $K/2$. Both the ordinary matching and its global complement
have $K^2/2$ hits. The circuit uses $\widetilde O(K^2)$ gates on
the **whole** space, without sorting the V runs by length.

## 1. A bounded list on every frontier

Represent a shape by two nonnegative partitions
$$
 U_r=(\lambda_r-b_i)_+,\qquad
 W_s=(b_i-\lambda_{n_j+1-s})_+,\qquad 1\le r,s\le n_j .
$$
Pad each by zeros to length $L$. Their sum of sizes is $\Phi$.
Recover row $r$ as $b_i+U_r-W_{n_j+1-r}$. Store just the starting
shape, and the changes to $U,W$ along the path from $R$ to $S$.
Use one signed record for each nonzero change of a coordinate.
Keep pending hits on the original table wires.

* Along a V step at column $j$ let $v_r$ be the physical selection
  in the direction of growth. The change relative to the baseline
  in row $r$ is $v_r-a_i$. Its absolute value counts exactly the
  corresponding unit of change to the two lists. This follows from
  $|x_+-y_+|+|(-x)_+-(-y)_+|=|x-y|$. Concatenate $v$ with the
  $q-j$ pending bits of that run. The result has $L$ positions and
  $h_i$ ones. Hence the total variation on this V step is at most
  $d_i$, even when the step is traversed backwards.
* Along an H step let $\lambda$ grow to $\mu$. Interlacing gives
  $\mu_r\ge\lambda_r\ge\mu_{r+1}$. Thus **both** lists increase
  coordinatewise, including the extra position at each end. The
  total variation equals the increase in $\Phi$.

Consequently V variation sums to at most $D$ and H variation
sums to at most $\Phi_{0q}(S)-\Phi_{p0}(R)+D$. This proves a
simultaneous $O(K+A)$ record bound. In particular the changing
bottom origin incurs no per-row rewrite. Initial and final
conversions from ordinary edge arrays use one $O(K^2)$-record
scan by row and edge, including prefix sums and its inverse.

## 2. A layer with no scan through the unoccupied modes

Process an antidiagonal of disjoint adjacent pairs. For cell
$(i,j)$ write $n=n_j$, $X=\lambda_{i,j-1}$ and
$Y=\lambda_{i-1,j}$. The path goes from $X$ through the valley
to $Y$, or through the peak to $Y$. Collapse its two edges to
their sum in the $U,W$ coordinates. Thus $X,Y$ remain queryable.
Keep the local degree $h$ equal to the incoming V length plus
the hit bit, or the outgoing V length. It can be computed from
the V edits and the bit. Use increasing content order with star
last on the raw lists
$$
 y_r=X_r-r \quad(1\le r<n),\qquad x_r=Y_r+1-r\quad(1\le r\le n).
$$
The input selection is the incoming V subset of $y$ and the
hit at the star. The output selection is the outgoing V subset
of $x$. For color zero keep the selection. For color one keep
its complement on these $n$ modes, including the complementary
star on input. The retained degree is $h$ or $n-h$, respectively,
bounded by $d_i$ on either side since the same later hits remain.

This Boolean description is reversible with sparse data. A nonzero
V edit identifies a physical row where $v_r\ne a_i$ and vice
versa. The list index and $n$ or $n-1$ determine that row. To
recover the V edit from a retained finite row, use the corresponding
endpoint $X$ or $Y$, move its deviation $\lambda_r-b_i$ by the
signed unit in the direction of the missing neighbor (using the
baseline of the endpoint), and take the differences of the two
positive parts. Other rows have zero edits. Subtract the oriented
V edits from the collapsed changes to recover the H edits. The
star gives the input bit. All degree, rank and collapsed data
are recoverable on both sides. Erase old records and the bit
before mixing. These operations use sorted sparse additions and
batched point queries. No per-cell copy of an endpoint is needed.

**Signs.** Keep the raw $n$-dimensional orthogonal matrix $C$.
Its untied part is the strict star matrix. The common coordinate
$x_r=y_r$ has a $+1$ wire and $x_{r+1}=y_r$ a $-1$ wire.
The signs follow by perturbation from the two sides of a pole.
The second wire is absent in every legal particle selection, so
this extension gives exactly the [physical minors](../induction/exterior-lemma.md#2-free-blocked-and-forced-coordinates).
As in [open complementation](open-window.md#1-an-exact-change-of-the-two-boundary-bases),
$\det C=(-1)^{n-1}$. For retained hole positions $I$ on input and
$J$ on output, Jacobi gives
$$
 \det C_{J^c,I^c}=
 (-1)^{n-1+\sum I+\sum J}\det C_{J,I}.
$$
Use positions in the complete ordered lists. Finite ranks are
$n-r$ on input and $n+1-r$ on output, with star rank $n$.
Apply these two diagonal signs and the constant even for zero
holes. There is no reversal of the retained list or exchange of
entire runs.

## 3. Querying the two ends

Build the [versioned moment trees](dense-flow.md#path-versions)
from the collapsed path, once per layer, on $U_r-r$ and $W_s-s$.
Only point edits occur in these trees. At a vertex of height $m$
and baseline $B$, split the physical ranks after the last positive
$U_r$, found by binary search. For ranks in the first part the
coordinate $\lambda_r-r$ is $B+(U_r-r)$. In the tail it is
$$
 B-m-1-(W_s-s),\qquad s=m+1-r .
$$
This includes any middle plateau. Any interval of physical ranks
therefore uses at most two moment queries followed by binomial
translation and reflection, with the extra unit for $x$. Point
queries and binary search on the complete decreasing lists convert
between row and content. This proves the interface for the
[two reciprocal residue measures](dense-flow.md#both-residue-measures-from-raw-lists)
without expanding individual profiles.

On one particle, check for a tie by point and inverse rank queries
on both lists. For a tie keep the coordinate and apply its sign.
Otherwise use the untied walk, for which ties cancel in both
residue measures. The output coordinate determines the same tag
on the ideal image, so erase it there. For finite precision this
is an isometry comparison on all wires. The raw transform is used
inside the [antisymmetric encoding](../compiler/exterior-wedge-compiler.md),
with the same particle procedure at every position. Hence all
permutation signs, including those of tied holes, are retained.

Allocate the layer's particle slots by sorting by invariant retained
degree and using $\min(L,\lfloor A/t\rfloor)$ slots at rank $t$,
with public tie breaking. Their total is $\widetilde O(K+A)$.
Empty slots are masked. Route by sorting and unroute from the
same invariants. Each polylogarithmic round of the walk uses
$\widetilde O(K+A)$ gates including all moment queries, binary
searches and reversals. The layer trees depend only on collapsed
edits and can be uncomputed. Reuse this workspace across $O(K)$
layers. Divide the error among polynomially many calls as in
[the walk estimate](dense-flow.md#walk-and-total-resources).
This proves (1) with bounded-arity gates, without unit-cost
indexed access.

[Small checks](../../../tests/test_two_ends.py) enumerate the
intermediate cuts in open and closed grids and compare the raw
particle and hole formulas against physical cell columns. They
test the signs including zero holes and the variation bound.
They do not simulate the finite-precision walk.
